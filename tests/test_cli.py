import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import pytest
import torch

from opensts.cli import main
from opensts.viz.telemetry import TelemetryWriter, inspect_run, read_events


@pytest.fixture(scope="module")
def training_runs():
    runs = Path(__file__).resolve().parent.parent / "runs"
    runs.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix="pytest-training-", dir=runs))


def test_cli_training_eval_and_checkpoint_retention(training_runs, capsys):
    ppo = training_runs / "ppo"
    assert main(["train", "--algo", "ppo", "--optimizer", "muon", "--tier", "tier1", "--steps", "2048", "--out", str(ppo)]) == 0
    events = list(read_events(ppo))
    metrics = [row for row in events if row["kind"] == "metrics"]
    assert sum(row["accepted_rows"] for row in metrics) == 2048
    assert sum(row["kind"] == "decision" for row in events) == 2048
    evaluations = [row for row in events if row["kind"] == "eval"]
    assert evaluations[-1]["win_rate"] >= evaluations[0]["win_rate"] + 0.2
    latest = ppo / "latest.pt"
    checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    assert latest.is_symlink() and len(list(ppo.glob("*-step-*.pt"))) == len(metrics)
    assert checkpoint["steps"] == 2048 and checkpoint["optimizer_steps"] == metrics[-1]["optimizer_steps"]
    assert {"raw", "ema", "optimizer", "torch_rng", "episode_rng", "actors", "action_rngs"} <= checkpoint.keys()
    assert checkpoint["ema"]["updates"] == checkpoint["optimizer_steps"] and len(checkpoint["actors"]) == 8
    capsys.readouterr()
    assert main(["compare", "--a", str(latest), "--b", "random", "--seeds", "32", "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["paired"]["win_rate_diff"] >= 0.15
    assert result["paired"]["floor_ci"][0] > 0
    assert main(["eval", "--checkpoint", str(latest), "--weights", "raw", "--mode", "sampled", "--seeds", "4"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["weights"] == "raw" and result["mode"] == "sampled" and result["episodes"] == 4
    assert main(["inspect", "--run-dir", str(ppo)]) == 0
    output = capsys.readouterr().out
    assert "Accepted 2,048" in output and "Cards played or picked" in output
    with pytest.raises(SystemExit, match="2"):
        main(["train", "--steps", "8", "--out", str(ppo)])
    assert len(list(ppo.glob("*-step-*.pt"))) == len(metrics)


def test_vtrace_cli_handles_partial_batch_and_console_entry(training_runs, capsys):
    run = training_runs / "vtrace"
    assert main(["train", "--algo", "vtrace", "--steps", "257", "--out", str(run)]) == 0
    rows = [row for row in read_events(run) if row["kind"] == "metrics"]
    assert [r["accepted_rows"] for r in rows] == [256, 1]
    capsys.readouterr()
    assert main(["bench", "--tier", "tier2", "--policy", "heuristic", "--seeds", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["tier"] == "tier2"
    result = subprocess.run([sys.executable, "-m", "opensts.cli", "profile", "--steps", "20"],
                            capture_output=True, text=True, check=True, timeout=10)
    assert json.loads(result.stdout)["steps"] == 20


def test_telemetry_append_and_invalid_event(tmp_path):
    writer = TelemetryWriter(tmp_path)
    writer.write("decision", choice="card", card="original")
    writer.write("decision", choice="end")
    assert len(list(read_events(tmp_path))) == 2
    assert "original 1 (100.0%)" in inspect_run(tmp_path)
    with pytest.raises(ValueError, match="Invalid telemetry"):
        writer.write("decision", timestamp=1)
    with writer.path.open("a") as stream:
        stream.write("broken\n")
    with pytest.raises(ValueError, match="line 3"):
        list(read_events(tmp_path))
