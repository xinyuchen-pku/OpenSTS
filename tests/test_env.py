from dataclasses import replace
from io import BytesIO
import struct

import numpy as np
import pytest
import torch

from opensts.bench.runner import HeuristicPolicy
from opensts.cli import profile_sandbox
from opensts.env.backends.rust_core import ReplayEquivalenceHarness
from opensts.env.backends.sandbox import CARDS, FLOORS, SandboxBackend
from opensts.env.base import OpenSTSVecEnv, tensor_observation
from opensts.env.protocol import MAX_PAYLOAD, ProtocolError, RemoteError, decode_observation, encode_error, encode_observation, read_observation
from opensts.env.types import Observation, ReplaySpec, SeedConfig


def test_protocol_roundtrip_and_frame_boundaries():
    env = SandboxBackend()
    obs = replace(env.reset(SeedConfig(2)), step_id=2**63 + 31, macro_mask=True)
    frame = encode_observation(obs)
    assert frame[:4] == struct.pack("<I", len(frame) - 4)
    assert frame[4:16] == struct.pack("<HHQ", 1, 3, obs.step_id)
    stream = BytesIO(frame + frame)
    for _ in range(2):
        copy = read_observation(stream)
        assert copy.macro_mask and copy.step_id == obs.step_id
        assert copy.schema_version == 1
        for field in ("entities", "candidates", "legal_mask", "context", "private"):
            np.testing.assert_array_equal(getattr(copy, field), getattr(obs, field))
    assert not stream.read()
    assert tensor_observation(obs).step_id.item() == obs.step_id - 2**64
    empty = Observation(obs.entities[:0], obs.candidates[:0], obs.legal_mask[:0], obs.context[:0])
    decoded = decode_observation(encode_observation(empty))
    assert decoded.entities.shape == (0, 12) and decoded.candidates.shape == (0, 22)
    assert decoded.private is None


def test_protocol_rejects_invalid_frames():
    frame = encode_observation(SandboxBackend().reset(SeedConfig(9)))
    corrupt = [b"", frame[:-1], frame + b"0", struct.pack("<I", MAX_PAYLOAD + 1),
               frame[:4] + b"\x02" + frame[5:], frame[:6] + b"\xff" + frame[7:],
               frame[:16] + b"\xff" + frame[17:], frame[:-1] + b"\x02"]
    for item in corrupt:
        with pytest.raises(ProtocolError):
            decode_observation(item)
    with pytest.raises(RemoteError, match="host busy"):
        decode_observation(encode_error("host busy"))
    with pytest.raises(ProtocolError, match="Trailing"):
        decode_observation(encode_error("host busy") + b"x")
    with pytest.raises(ProtocolError, match="UTF-8"):
        decode_observation(struct.pack("<II", 0xFFFFFFFF, 1) + b"\xff")
    obs = SandboxBackend().reset(SeedConfig(0))
    with pytest.raises(ProtocolError, match="Legal mask"):
        encode_observation(replace(obs, legal_mask=obs.legal_mask[:-1]))


def test_sandbox_checkpoint_reseed_and_illegal_actions():
    env = SandboxBackend()
    seed = SeedConfig(3, 4, 5)
    root = env.reset(seed)
    snapshot = env.checkpoint()
    baseline = encode_observation(root)
    assert encode_observation(env.reset(SeedConfig(3, 56, 99))) == baseline
    with pytest.raises(ValueError, match="Illegal"):
        env.step(100)
    assert env.observe().step_id == 0
    step = env.step(0)
    assert step.obs.step_id == 1 and step.reward < 0
    assert encode_observation(env.replay(ReplaySpec(snapshot, (0,)))) == encode_observation(step.obs)
    env.rewind(snapshot)
    env.reseed(12)
    a = env.step(0)
    env.rewind(snapshot)
    env.reseed(12)
    b = env.step(0)
    assert encode_observation(a.obs) == encode_observation(b.obs)
    assert encode_observation(env.rewind(snapshot)) == baseline
    with pytest.raises(ValueError, match="another"):
        SandboxBackend().rewind(snapshot)


def test_sandbox_combat_effects_and_truncation():
    env = SandboxBackend(max_steps=6)
    env.reset(SeedConfig(11))
    s = env.state
    s.hand = [2, 3, 4, 5, 0]
    env.reseed(20)
    start_hp = s.enemy_hp
    env.step(1)
    assert s.vulnerable == 2 and s.enemy_hp == start_hp - 4
    env.step(1)
    assert s.weak == 2 and s.block == 4
    hand = len(s.hand)
    env.step(1)
    assert len(s.hand) >= hand and 4 not in s.discard
    env.step(1)
    assert s.power == 2 and 5 not in s.discard
    hit = env.step(11)
    assert s.potions == 0 and not hit.obs.legal_mask[11]
    final = env.step(0)
    assert final.truncated and not final.terminated and not final.obs.legal_mask.any()
    assert CARDS[4].exhaust


@pytest.mark.parametrize("tier,target", FLOORS.items())
def test_sandbox_tier_progression(tier, target):
    env = SandboxBackend(tier, stratum=0)
    obs = env.reset(SeedConfig(78))
    policy = HeuristicPolicy()
    rng = np.random.default_rng(0)
    rewards = rests = False
    while obs.legal_mask.any():
        # Hold HP constant in this mechanics test to reach each act boundary.
        if env.state.phase == "combat" and env.state.hp < 22:
            env.state.hp = env.max_hp
            env.reseed(obs.step_id)
            obs = env.observe()
        if env.state.phase == "reward":
            rewards = True
            action = 1
        elif env.state.phase == "rest":
            rests = True
            action = 1 if obs.legal_mask[1] else 0
        else:
            action = policy.choose(obs, rng)
        result = env.step(action)
        obs = result.obs
    assert result.terminated and result.info["win"] and result.info["floor"] == target
    assert rewards == rests == (tier != "tier1")
    if tier != "tier1":
        assert 9 in env.state.deck and len(env.state.deck) == 8 + target - 1
    if tier == "tier3":
        assert env.state.relics == 2


def test_vector_buffers_alias_and_copy():
    envs = [SandboxBackend(), SandboxBackend()]
    vec = OpenSTSVecEnv(envs, max_entities=15, max_candidates=15)
    view = vec.reset([SeedConfig(1), SeedConfig(2)])
    assert view.entities.is_contiguous() and view.context.is_contiguous()
    assert view.entities.data_ptr() == vec.tensors().entities.data_ptr()
    assert not view.legal_mask[:, 12:].any()
    assert view.entities[:, 12:].count_nonzero() == 0
    retained = view.clone()
    with pytest.raises(ValueError, match="Illegal"):
        vec.step([0, 14])
    assert view.step_id.tolist() == [0, 0]
    vec.step([0, 0])
    assert view.step_id.tolist() == [1, 1] and retained.step_id.tolist() == [0, 0]
    assert isinstance(view.entities, torch.Tensor)
    vec.reset_at(1, SeedConfig(8))
    assert view.step_id.tolist() == [1, 0]


def test_replay_harness_and_speed():
    seed = SeedConfig(31)
    harness = ReplayEquivalenceHarness()
    a, b = SandboxBackend(), SandboxBackend()
    report = harness.verify(a, b, seed, [0, 0, 0], capture_every=2)
    assert report.decisions == 3 and len(report.digests) == 4
    assert all(value > 0 for value in report.timings["a"].values())
    with pytest.raises(AssertionError, match="Observation mismatch"):
        harness.verify(SandboxBackend(stratum=0), SandboxBackend(stratum=2), seed, [0])
    assert profile_sandbox(2000)["steps_per_s"] > 2000
