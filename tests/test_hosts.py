from pathlib import Path
import sys

import pytest

from opensts.env.backends.rust_core import ReplayEquivalenceHarness, RustCoreBackend
from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.backends.sts2_csharp import STS2Config, STS2CSharpBackend
from opensts.env.protocol import ProtocolError, RemoteError
from opensts.env.types import SeedConfig

HOST = str(Path(__file__).with_name("fake_host.py"))


def test_native_and_csharp_protocol(tmp_path, monkeypatch):
    monkeypatch.setenv("STS2_GAME_DIR", str(tmp_path))
    monkeypatch.setenv("OPENSTS_STS2_HOST", sys.executable)
    seed = SeedConfig(115, 1, 2)
    harness = ReplayEquivalenceHarness()
    with STS2CSharpBackend(STS2Config(host_args=(HOST,))) as csharp, RustCoreBackend(
        (sys.executable, HOST), short_step=False
    ) as native:
        assert csharp.capabilities.compact_observation and native.capabilities.replay
        report = harness.verify(csharp, native, seed, (0, 0, 0), capture_every=2)
        assert report.decisions == 3
        assert harness.verify(SandboxBackend(), native, seed, (0, 0)).decisions == 2
        with pytest.raises(RemoteError, match="fixture seed"):
            csharp.reset(SeedConfig(-1))
        csharp.reset(seed)
        original = csharp.checkpoint()
        csharp.reseed(99)
        assert csharp.observe().step_id == 0
        csharp.reset(seed)
        with pytest.raises(ValueError, match="episode"):
            csharp.rewind(original)


def test_host_actionable_errors_and_checkpoint_guard(tmp_path, monkeypatch):
    monkeypatch.delenv("STS2_GAME_DIR", raising=False)
    monkeypatch.delenv("OPENSTS_STS2_HOST", raising=False)
    with pytest.raises(RuntimeError, match="STS2_GAME_DIR"):
        STS2CSharpBackend()
    with pytest.raises(RuntimeError, match="compatible C# host"):
        STS2CSharpBackend(STS2Config(game_dir=tmp_path))
    with RustCoreBackend((sys.executable, HOST, "--bad-guard")) as host:
        host.reset(SeedConfig(19))
        with pytest.raises(ProtocolError, match="decision count"):
            host.checkpoint()
