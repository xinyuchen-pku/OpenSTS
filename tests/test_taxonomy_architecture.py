from dataclasses import replace
import json
import math
import pickle

import numpy as np
import pytest
import torch

from opensts.algos.bc import BehaviorCloningLearner
from opensts.algos.masked_ppo import MaskedPPOTrainer, PPOConfig
from opensts.algos.registry import ALGORITHM_REGISTRY, AlgorithmFamily, EvaluationTrack, list_algorithms
from opensts.algos.search import batched_policy_adapter
from opensts.algos.trajectory import TrajectoryBatch
from opensts.algos.vtrace_impala import VTraceConfig, VTraceLearner
from opensts.bench.runner import BenchmarkRunner
from opensts.bench.suites import SUITES
from opensts.env.backends.native_sandbox import NativeVecEnv
from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.base import EnvBackend, PipelinedVecEnv, TensorObservation, tensor_observation
from opensts.env.curriculum import FailureDrivenRestartCurriculum, UniformCurriculum
from opensts.env.types import BackendCapabilities, Observation, SeedConfig, StateSnapshot, StepResult
from opensts.models.entity_net import ActorCriticOutput, EntityActorCritic, EntityNetConfig, ModelOutput
from opensts.models.entity_transformer import EntityTransformerActorCritic
from opensts.trainers import GymMaskableEnv, PufferVecAdapter, StructuredTextSerializer, agent_to_policy_fn


class TwoDecisionBackend(EnvBackend):
    """First choose candidate 1, then candidate 0 loses and candidate 2 wins."""

    capabilities = BackendCapabilities(checkpoint=True, rewind=True, replay=True)

    def __init__(self, *, truncate: bool = False) -> None:
        self.truncate = truncate
        self.episode = 0

    def reset(self, seeds: SeedConfig) -> Observation:
        self.seed = seeds.scenario_seed
        self.position = 0
        self.episode += 1
        return self.observe()

    def observe(self) -> Observation:
        mask = ((False, True, False), (True, False, True), (False, False, False))[self.position]
        return Observation(np.array([[1, self.seed % 97], [0, 0]], dtype=np.float32),
                           np.array([[-1, 10], [0, 20], [0, 30]], dtype=np.float32),
                           np.array(mask, dtype=np.bool_), np.array([self.position], dtype=np.float32),
                           np.array([123456], dtype=np.float32), macro_mask=self.position == 0, step_id=self.position)

    def step(self, action: int) -> StepResult:
        assert self.observe().legal_mask[action]
        self.position += 1
        done = self.position == 2
        win = done and action == 2 and not self.truncate
        return StepResult(self.observe(), float(win), done and not self.truncate, done and self.truncate,
                          {"win": win, "floor": int(win)})

    def checkpoint(self) -> StateSnapshot:
        return StateSnapshot((self, self.episode), self.position)

    def rewind(self, snapshot: StateSnapshot) -> Observation:
        if snapshot.payload != (self, self.episode):
            raise ValueError("Snapshot is from another episode")
        self.position = snapshot.step_id
        return self.observe()


def test_uniform_curriculum_samples_reproducible_scenario_seeds():
    def collect():
        curriculum = UniformCurriculum()
        backend, rng = TwoDecisionBackend(), np.random.default_rng(13)
        seeds = []
        for _ in range(5):
            obs, start = curriculum.prepare_episode(backend, rng)
            assert obs.step_id == 0 and not start.restarted
            assert start.spec.seeds.scenario_seed == backend.seed
            seeds.append(backend.seed)
            curriculum.record_outcome(start, won=False, floor=0)
        assert curriculum.stats() == {"fresh_episodes": 5}
        return seeds

    assert collect() == collect()
    assert len(set(collect())) == 5


def test_failure_restarts_replay_pre_failure_tape_and_track_recovery():
    training, replay = TwoDecisionBackend(), TwoDecisionBackend()
    rng = np.random.default_rng(31)
    curriculum = FailureDrivenRestartCurriculum(capacity=2, restart_prob=1)
    _, start = curriculum.prepare_episode(training, rng)
    pre_failure = training.step(1).obs
    assert training.step(0).terminated
    curriculum.record_outcome(start, won=False, floor=0, failure_tape=(1,))
    obs, restarted = curriculum.prepare_episode(replay, rng)
    assert restarted.restarted and restarted.spec.seeds == start.spec.seeds
    assert restarted.spec.tape == (1,) and obs.step_id == pre_failure.step_id
    np.testing.assert_array_equal(obs.legal_mask, pre_failure.legal_mask)
    np.testing.assert_array_equal(obs.entities, pre_failure.entities)
    assert replay.step(2).info["win"]
    curriculum.record_outcome(restarted, won=True, floor=1)
    _, restarted = curriculum.prepare_episode(replay, rng)
    assert curriculum.stats()["restart_win_rate"] == 1.0
    assert not replay.step(0).info["win"]
    curriculum.record_outcome(restarted, won=False, floor=0)
    assert curriculum.stats() == {"fresh_episodes": 1, "pool_size": 2, "restarts_served": 2,
                                  "restart_wins": 1, "restart_win_rate": 0.5}
    obs, _ = curriculum.prepare_episode(replay, rng)
    assert obs.step_id == 1


def test_failure_ring_evicts_oldest_and_stale_snapshot_is_discarded():
    backend, rng = TwoDecisionBackend(), np.random.default_rng(22)
    curriculum = FailureDrivenRestartCurriculum(capacity=1, restart_prob=0)
    for _ in range(2):
        _, start = curriculum.prepare_episode(backend, rng)
        backend.step(1)
        backend.step(0)
        curriculum.record_outcome(start, won=False, floor=0, failure_tape=(1,))
    curriculum.restart_prob = 1
    _, restarted = curriculum.prepare_episode(backend, rng)
    assert restarted.spec.seeds == start.spec.seeds and curriculum.stats()["pool_size"] == 1

    snapshots = FailureDrivenRestartCurriculum(capacity=1, restart_prob=1)
    _, start = snapshots.prepare_episode(backend, rng)
    backend.step(1)
    snapshot = backend.checkpoint()
    backend.step(0)
    snapshots.record_outcome(start, won=False, floor=0, failure_snapshot=snapshot)
    _, fresh_on_another_backend = snapshots.prepare_episode(TwoDecisionBackend(), rng)
    assert not fresh_on_another_backend.restarted
    obs, started = snapshots.prepare_episode(backend, rng)
    assert started.restarted and obs.step_id == snapshot.step_id
    backend.reset(SeedConfig(1))
    obs, started = snapshots.prepare_episode(backend, rng)
    assert not started.restarted and obs.step_id == 0 and not snapshots.stats()["pool_size"]


@pytest.mark.parametrize("distributional", [False, True])
def test_entity_transformer_output_mask_heads_padding_and_privacy(distributional):
    torch.manual_seed(14)
    obs = tensor_observation(TwoDecisionBackend().reset(SeedConfig(3)))
    config = EntityNetConfig(2, 2, 1, private_features=1, hidden=16, aux_future_value=True)
    model = EntityTransformerActorCritic(config, num_layers=2, distributional_critic=distributional,
                                          num_bins=9, v_min=-1, v_max=1)
    output = model(obs)
    assert type(output) is ActorCriticOutput is ModelOutput
    assert torch.isneginf(output.logits[~obs.legal_mask]).all()
    assert torch.isfinite(output.value).all() and output.value.shape == (1,)
    assert output.distribution().probs.tolist() == [[0.0, 1.0, 0.0]]
    assert output.future_value is not None
    torch.testing.assert_close(output.logits, model(replace(obs, private=obs.private + 100)).logits)
    torch.testing.assert_close(output.logits, model(replace(obs, entities=obs.entities[:, :1])).logits)
    no_entities = model(replace(obs, entities=obs.entities[:, :0]))
    assert torch.isfinite(no_entities.logits[obs.legal_mask]).all() and torch.isfinite(no_entities.value).all()
    combat = model(replace(obs, macro_mask=~obs.macro_mask))
    assert not torch.equal(combat.logits, output.logits)
    if distributional:
        assert output.value_logits is not None and output.value_logits.shape == (1, 9)
        torch.testing.assert_close(output.value, output.value_logits.softmax(-1) @ model.value_atoms)
        target = torch.tensor([0.0], requires_grad=True)
        loss = model.distributional_loss(output.value_logits, target)
        loss.backward()
        assert model.macro_value_head.weight.grad.abs().sum() > 0 and target.grad is None
        center = torch.tensor([[0., 0., 0., 2., 3., 2., 0., 0., 0.]])
        assert model.distributional_loss(center, target) < model.distributional_loss(center, torch.tensor([1.0]))
        torch.testing.assert_close(model.distributional_loss(center, torch.tensor([1.])),
                                   model.distributional_loss(center, torch.tensor([100.])))
    else:
        assert output.value_logits is None
        with pytest.raises(ValueError, match="Enable"):
            model.distributional_loss(output.value.unsqueeze(-1), output.value)


@torch.no_grad()
def _training_batch(model, backend):
    obs = backend.reset(SeedConfig(109))
    history, next_history, actions, rewards, log_probs, values, next_values = ([] for _ in range(7))
    for _ in range(3):
        row = tensor_observation(obs)
        out = model(row)
        action = out.logits.argmax(-1)
        step = backend.step(int(action[0]))
        following = tensor_observation(step.obs)
        history.append(row)
        next_history.append(following)
        actions.append(action)
        rewards.append([step.reward])
        log_probs.append(out.distribution().log_prob(action))
        values.append(out.value)
        next_values.append(model(following).value)
        assert not (step.terminated or step.truncated)
        obs = step.obs
    shape = (3, 1)
    empty = torch.zeros(shape, dtype=torch.bool)
    return TrajectoryBatch(TensorObservation.stack(history), TensorObservation.stack(next_history), torch.stack(actions),
                           torch.tensor(rewards), empty, empty, torch.stack(log_probs), torch.zeros(shape, dtype=torch.long),
                           torch.stack(values), torch.stack(next_values), ~empty)


@pytest.mark.parametrize("distributional", [False, True])
@pytest.mark.parametrize("on_policy", [False, True])
def test_transformer_runs_native_training_ema_and_batched_search(distributional, on_policy):
    torch.manual_seed(5)
    env = SandboxBackend()
    obs = env.reset(SeedConfig(109))
    config = EntityNetConfig(12, 22, 10, private_features=2, hidden=16)
    model = EntityTransformerActorCritic(config, num_layers=1, distributional_critic=distributional)
    model.eval()
    batch = _training_batch(model, env)
    trainer = (MaskedPPOTrainer(model, PPOConfig(epochs=1, target_kl=None, bf16=True)) if on_policy
               else VTraceLearner(model, VTraceConfig()))
    before = model.entity_projection.weight.detach().clone()
    metrics = trainer.update(batch)
    assert metrics.accepted_rows == 3 and metrics.optimizer_steps == trainer.ema.updates == 1
    assert math.isfinite(metrics.value_loss) and metrics.grad_norm > 0
    assert not torch.equal(before, model.entity_projection.weight)
    model.eval()
    with trainer.ema.average_parameters(model):
        policy = batched_policy_adapter(model)
        scores, value = policy(obs)
        batched_scores, batched_values = policy.batch_policy([obs, obs])
        np.testing.assert_allclose(batched_scores[0], scores, atol=1e-6)
        assert batched_values[0] == pytest.approx(value, abs=1e-6)
        assert np.isneginf(scores[~obs.legal_mask]).all()


def test_behavior_cloning_improves_legal_accuracy_and_value_fit():
    torch.manual_seed(70)
    backend = TwoDecisionBackend()
    backend.reset(SeedConfig(5))
    obs = tensor_observation(backend.step(1).obs)
    model = EntityActorCritic(EntityNetConfig(2, 2, 1, hidden=16))
    with torch.no_grad():
        for param in model.combat_query.parameters():
            param.zero_()
        model.combat_policy_head.weight.zero_()
    learner = BehaviorCloningLearner(model, learning_rate=0.02, value_coef=0.5)
    actions, values = torch.tensor([2]), torch.tensor([0.75])
    first = learner.update(obs, actions, value_targets=values)
    for _ in range(39):
        last = learner.update(obs, actions, value_targets=values)
    assert first.legal_accuracy == 0 and last.legal_accuracy == 1
    assert last.loss < first.loss * 0.25 and last.value_loss < first.value_loss
    with pytest.raises(ValueError, match="legal"):
        learner.update(obs, torch.tensor([1]), value_targets=values)


def test_algorithm_registry_lookup_and_filtering():
    assert ALGORITHM_REGISTRY["masked_ppo"].implementation is MaskedPPOTrainer
    assert ALGORITHM_REGISTRY["behavior_cloning"].implementation is BehaviorCloningLearner
    assert {entry.family for entry in list_algorithms()} == set(AlgorithmFamily)
    assert [entry.name for entry in list_algorithms(AlgorithmFamily.OFF_POLICY)] == ["vtrace_impala"]
    assert {track.value for track in EvaluationTrack} == {
        "zero_search_greedy", "test_time_search", "pure_solver", "llm_agent",
    }


def test_gym_maskable_env_collects_failure_and_restarts_from_the_previous_decision():
    curriculum = FailureDrivenRestartCurriculum(restart_prob=1)
    env = GymMaskableEnv(TwoDecisionBackend(), curriculum=curriculum, max_entities=3, max_candidates=4)
    with pytest.raises(RuntimeError, match="Reset"):
        env.action_masks()
    obs, info = env.reset(seed=5)
    assert not info["restarted"] and pickle.loads(pickle.dumps(info)) == info
    assert obs["entities"].shape == (6,) and "private" not in obs
    assert env.action_masks().tolist() == [False, True, False, False]
    obs["legal_mask"][:] = False
    with pytest.raises(ValueError, match="Illegal"):
        env.step(3)
    before_loss, _, term, trunc, _ = env.step(1)
    assert not term and not trunc
    _, reward, term, trunc, info = env.step(0)
    assert term and not trunc and not info["win"] and reward == 0.0
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(0)
    obs, info = env.reset()
    assert info["restarted"]
    for key, expected in before_loss.items():
        np.testing.assert_array_equal(obs[key], expected)
    _, reward, term, trunc, info = env.step(2)
    assert term and not trunc and info["win"] and reward == 1.0
    assert curriculum.stats()["restart_win_rate"] == 1.0
    env.close()


def test_gym_maskable_env_excludes_time_limits_from_failure_pool():
    curriculum = FailureDrivenRestartCurriculum(restart_prob=1)
    env = GymMaskableEnv(TwoDecisionBackend(truncate=True), curriculum=curriculum)
    env.reset(seed=2)
    env.step(1)
    _, _, term, trunc, _ = env.step(0)
    assert not term and trunc
    _, info = env.reset()
    assert not info["restarted"] and curriculum.stats()["pool_size"] == 0
    env.close()


def test_puffer_native_packs_reusable_buffers_and_preserves_truncated_observation():
    seeds = [SeedConfig(2), SeedConfig(3)]
    with NativeVecEnv(2, max_steps=1) as env, NativeVecEnv(2, max_steps=1) as reference:
        adapter = PufferVecAdapter(env, seed=8)
        observations, _ = adapter.reset(seeds)
        expected = reference.reset(seeds)
        assert observations.flags.c_contiguous and adapter.action_masks.flags.c_contiguous
        assert np.shares_memory(adapter.action_masks, env.tensors().legal_mask.numpy())
        actions = adapter.action_masks.argmax(axis=1).astype(np.int32)
        reference.step(actions)
        expected_final = np.concatenate([tensor.numpy().reshape(2, -1) for tensor in
                                         (expected.entities, expected.candidates, expected.context,
                                          expected.macro_mask)], axis=1)
        current, rewards, terminals, truncations, info = adapter.step(actions)
        assert current is observations and rewards is adapter.rewards and rewards.flags.c_contiguous
        assert not terminals.any() and truncations.all()
        assert env.tensors().step_id.tolist() == [0, 0] and adapter.action_masks.any(axis=1).all()
        for row, terminal in enumerate(info):
            np.testing.assert_array_equal(terminal["final_observation"], expected_final[row])
            np.testing.assert_array_equal(terminal["final_action_mask"], expected.legal_mask[row].numpy())
            assert "win" in terminal["final_info"]
        adapter.step(adapter.action_masks.argmax(axis=1))
        np.testing.assert_array_equal(info[0]["final_observation"], expected_final[0])


def test_puffer_pipelined_vector_resets_only_completed_rows():
    vec = PipelinedVecEnv([SandboxBackend(max_steps=1), SandboxBackend(max_steps=10)])
    adapter = PufferVecAdapter(vec, seed=26)
    adapter.reset([SeedConfig(3), SeedConfig(4)])
    _, _, _, truncations, info = adapter.step(adapter.action_masks.argmax(axis=1))
    assert truncations.tolist() == [True, False] and info[1] == {}
    assert vec.tensors().step_id.tolist() == [0, 1]
    adapter.close()


def test_structured_text_is_deterministic_budgeted_and_lists_every_legal_index():
    backend = TwoDecisionBackend()
    backend.reset(SeedConfig(5))
    obs = backend.step(1).obs
    obs = replace(obs, entities=np.tile(obs.entities + 1, (100, 1)))
    serializer = StructuredTextSerializer(max_tokens=360, token_counter=lambda text: 2 * len(text))
    text = serializer.serialize(obs)
    assert text == serializer.serialize(obs) and 2 * len(text) <= 360
    result = json.loads(text)
    assert result["truncated"] and result["phase"] == "combat" and result["step_id"] == 1
    assert [action["index"] for action in result["legal_actions"]] == [0, 2]
    assert "123456" not in text
    with pytest.raises(ValueError, match="legal action indices"):
        StructuredTextSerializer(max_tokens=20).serialize(obs)


def test_custom_decision_agent_is_callable_and_runs_in_benchmark():
    class LastLegalAgent:
        def decide(self, obs, rng):
            assert obs.private is None
            decision = json.loads(StructuredTextSerializer().serialize(obs))
            return decision["legal_actions"][-1]["index"]

    policy = agent_to_policy_fn(LastLegalAgent(), name="last legal")
    backend = TwoDecisionBackend()
    start = backend.reset(SeedConfig(2))
    assert policy(start, np.random.default_rng(5)) == 1
    scenarios = SUITES["tier1"].scenarios(3)
    result = BenchmarkRunner().evaluate(policy, scenarios, backend_factory=lambda _: TwoDecisionBackend())
    assert result.policy == "last legal" and result.win_rate == 1.0 and result.mean_floor == 1.0
    assert [episode.seeds for episode in result.episodes] == [scenario.seeds for scenario in scenarios]

    class IllegalAgent:
        def decide(self, obs, rng):
            return 0

    with pytest.raises(ValueError, match="illegal action"):
        agent_to_policy_fn(IllegalAgent())(start, np.random.default_rng(5))
