from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from opensts.algos.masked_ppo import MaskedPPOTrainer, PPOConfig
from opensts.algos.muon import Muon, PartitionedOptimizer, orthogonalize
from opensts.algos.teacher_replay import TeacherPreferenceRecord, TeacherReplayBuffer, preference_loss
from opensts.algos.trajectory import RolloutBuffer, RolloutStep, generalized_advantage, vtrace_targets
from opensts.algos.vtrace_impala import VTraceConfig, VTraceLearner
from opensts.cli import sandbox_model
from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.base import OpenSTSVecEnv
from opensts.env.types import SeedConfig
from opensts.models.ema import ExponentialMovingAverage
from opensts.models.entity_net import EntityActorCritic


def _rollout(model, *, version=0, count=5):
    vec = OpenSTSVecEnv([SandboxBackend(max_steps=3), SandboxBackend(max_steps=8)])
    vec.reset([SeedConfig(1), SeedConfig(2)])
    buffer = RolloutBuffer()
    with torch.no_grad():
        for tick in range(count):
            obs = vec.tensors().clone()
            result = model(obs)
            actions = result.logits.argmax(-1)
            steps = vec.step(actions.tolist())
            next_obs = vec.tensors()
            buffer.append(RolloutStep(obs, next_obs, actions, torch.tensor([s.reward for s in steps]),
                                      torch.tensor([s.terminated for s in steps]), torch.tensor([s.truncated for s in steps]),
                                      result.distribution().log_prob(actions), torch.full((2,), version, dtype=torch.long),
                                      result.value, model(next_obs).value, torch.ones(2, dtype=torch.bool)))
            for i, step in enumerate(steps):
                if step.terminated or step.truncated:
                    vec.reset_at(i, SeedConfig(tick + 10))
    return buffer.batch(0.01)


def test_actor_privacy_macro_and_detached_auxiliary():
    obs = OpenSTSVecEnv([SandboxBackend(), SandboxBackend()]).reset([SeedConfig(1), SeedConfig(2)])
    model = EntityActorCritic(replace(sandbox_model().config, aux_future_value=True))
    output = model(obs)
    changed = model(replace(obs, private=obs.private + 100))
    torch.testing.assert_close(output.logits, changed.logits)
    assert not torch.equal(output.value, changed.value)
    assert torch.isneginf(output.logits[~obs.legal_mask]).all()
    dist = output.distribution()
    assert dist.probs[~obs.legal_mask].count_nonzero() == 0
    assert torch.isfinite(dist.entropy()).all()
    macro = model(replace(obs, macro_mask=torch.ones(2, dtype=torch.bool)))
    assert not torch.equal(macro.logits, output.logits)
    assert output.future_value is not None
    output.future_value.sum().backward()
    assert model.future_value_head.weight.grad is not None
    assert model.critic_body.weight.grad is None
    assert model.entity_body.weight.grad is None
    with pytest.raises(ValueError, match="legal logit"):
        model(replace(obs, legal_mask=torch.zeros_like(obs.legal_mask))).distribution()


def test_muon_partition_and_ema_restore():
    torch.manual_seed(1)
    model = sandbox_model()
    optimizer = PartitionedOptimizer(model)
    muon = optimizer.optimizers["muon"]
    adam = optimizer.optimizers["adamw"]
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adam.param_groups for p in group["params"]}
    assert not muon_ids & adam_ids
    assert muon_ids | adam_ids == {id(p) for p in model.parameters()}
    assert id(model.entity_body.weight) in muon_ids
    assert id(model.kind_embedding.weight) in adam_ids and id(model.combat_policy_head.weight) in adam_ids
    with pytest.raises(ValueError, match="two dimensions"):
        Muon([nn.Parameter(torch.ones(4))])
    value = torch.randn(8, 3, 2)
    assert orthogonalize(value).shape == value.shape
    assert orthogonalize(torch.zeros_like(value)).count_nonzero() == 0
    ema = ExponentialMovingAverage(model, 0.5)
    baseline = model.entity_body.weight.detach().clone()
    optimizer.zero_grad()
    model.entity_body.weight.square().sum().backward()
    optimizer.step()
    raw = model.entity_body.weight.detach().clone()
    assert not torch.equal(baseline, raw)
    ema.update(model)
    state = ema.state_dict()
    restored = ExponentialMovingAverage(model)
    restored.load_state_dict(state)
    with pytest.raises(RuntimeError, match="test restore"):
        with restored.average_parameters(model):
            torch.testing.assert_close(model.entity_body.weight, (baseline + raw) / 2)
            raise RuntimeError("test restore")
    torch.testing.assert_close(model.entity_body.weight, raw)
    optimizer.load_state_dict(optimizer.state_dict())


def test_gae_and_vtrace_stops_traces_at_boundaries():
    model = sandbox_model()
    batch = _rollout(model, count=4)
    shape = batch.actions.shape
    reward = torch.ones(shape)
    values = torch.zeros(shape)
    next_values = torch.full(shape, 2.0)
    valid = torch.ones(shape, dtype=torch.bool)
    terminal, truncated = torch.zeros_like(valid), torch.zeros_like(valid)
    terminal[1, 0] = True
    truncated[1, 1] = True
    valid[2, 0] = False
    batch = replace(batch, rewards=reward, values=values, next_values=next_values, valid=valid,
                    terminated=terminal, truncated=truncated)
    targets, adv = generalized_advantage(batch, valid, gamma=1, gae_lambda=1)
    expected = torch.tensor([[4., 6.], [1., 3.], [0., 6.], [3., 3.]])
    torch.testing.assert_close(targets, expected)
    torch.testing.assert_close(adv, expected)
    result, policy = vtrace_targets(batch, batch.behavior_logp, values, next_values, valid, gamma=1)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(policy, expected)
    tilted, _ = vtrace_targets(batch, batch.behavior_logp - np.log(4), values, next_values, valid, gamma=1)
    torch.testing.assert_close(tilted, expected / 4 - torch.tensor([[0.1875, 0.5625], [0, 0], [0, 0.5625], [0, 0]]))


def test_ppo_updates_staleness_kl_and_bf16():
    torch.manual_seed(11)
    model = sandbox_model()
    trainer = MaskedPPOTrainer(model, PPOConfig(bf16=True, minibatch_size=4, epochs=2))
    batch = _rollout(model)
    result = trainer.update(batch)
    assert result.accepted_rows == 10 and 0 < result.optimizer_steps <= 6
    assert result.grad_norm > 0 and result.accepted_sps > 0 and trainer.ema.updates == result.optimizer_steps
    stale = trainer.update(batch)
    assert stale.stale_rows == 10 and not stale.accepted_rows and stale.policy_version == 1
    future = replace(batch, policy_version=torch.full_like(batch.policy_version, 2))
    with pytest.raises(ValueError, match="future"):
        trainer.update(future)
    new = _rollout(model, version=trainer.policy_version)
    shifted = replace(new, behavior_logp=new.behavior_logp - 4)
    early = trainer.update(shifted)
    assert early.early_stop and early.optimizer_steps == result.optimizer_steps and early.approx_kl > 1


def test_vtrace_accepts_lagged_policy_and_rejects_old_rows():
    torch.manual_seed(9)
    model = sandbox_model()
    learner = VTraceLearner(model, VTraceConfig(max_lag=2))
    batch = _rollout(model)
    learner.policy_version = 2
    with torch.no_grad():
        model.combat_policy_head.weight.add_(0.5)
    result = learner.update(batch)
    assert result.accepted_rows == 10 and result.max_lag == 2 and result.approx_kl > 0
    assert result.optimizer_steps == 1 and result.grad_norm > 0 and learner.ema.updates == 1
    stale = learner.update(batch)
    assert stale.stale_rows == 10 and stale.optimizer_steps == 1


def test_teacher_sampling_losses_and_gradient_attribution():
    env = SandboxBackend()
    obs = env.reset(SeedConfig(1))
    valid = np.flatnonzero(obs.legal_mask)
    strict = TeacherPreferenceRecord(obs, obs.candidates, int(valid[1]), int(valid[0]), confidence=0.9)
    critic = replace(strict, comparison_type="critic", confidence=0.6, source_policy_version=2)
    buffer = TeacherReplayBuffer(capacity=4, mix_ratio=0.5, critic_fraction=0.25)
    buffer.add(strict)
    assert buffer.sample(8) == []
    buffer.add(critic)
    sample = buffer.sample(8)
    assert len(sample) == 8 and sum(row.comparison_type == "critic" for row in sample) == 2
    assert not sample[0].legal_candidates.flags.writeable
    with pytest.raises(ValueError, match="Invalid teacher"):
        buffer.add(replace(strict, rejected_idx=strict.preferred_idx))
    logits = torch.zeros(1, len(obs.legal_mask))
    high = logits.clone()
    high[0, strict.preferred_idx] = 2
    assert preference_loss(high, [strict]) < preference_loss(logits, [strict])
    assert preference_loss(high, [strict], "kl") < preference_loss(logits, [strict], "kl")
    model = sandbox_model()
    trainer = MaskedPPOTrainer(model, PPOConfig(optimizer="adamw", epochs=1, target_kl=None), teacher=buffer)
    result = trainer.update(_rollout(model))
    assert result.teacher_rows == 10 and result.ppo_grad_norm > 0 and result.teacher_grad_norm > 0
