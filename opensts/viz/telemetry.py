"""Append-only run events and a terminal summary."""

from collections import Counter
import json
from pathlib import Path
import time
from typing import Any, Iterator, Literal

EventKind = Literal["metrics", "eval", "decision"]


class TelemetryWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "events.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind: EventKind, **fields: Any) -> None:
        if kind not in ("metrics", "eval", "decision") or {"kind", "timestamp"} & fields.keys():
            raise ValueError("Invalid telemetry event")
        line = json.dumps({"kind": kind, "timestamp": time.time(), **fields}, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def read_events(run_dir: str | Path) -> Iterator[dict[str, Any]]:
    with (Path(run_dir) / "events.jsonl").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("kind") not in ("metrics", "eval", "decision"):
                    raise ValueError("Unknown event kind")
            except ValueError as error:
                raise ValueError(f"Invalid telemetry on line {number}") from error
            yield event


def inspect_run(run_dir: str | Path) -> str:
    metrics = []
    evaluations = []
    choices: Counter[str] = Counter()
    cards: Counter[str] = Counter()
    for event in read_events(run_dir):
        if event["kind"] == "metrics":
            metrics.append(event)
        elif event["kind"] == "eval":
            evaluations.append(event)
        else:
            if "choice" in event:
                choices[str(event["choice"])] += 1
            if "card" in event:
                cards[str(event["card"])] += 1
    lines = ["OpenSTS run summary"]
    if metrics:
        rows = sum(event["accepted_rows"] for event in metrics)
        phases = {name: sum(event[name] for event in metrics) for name in ("t_collect", "t_prep", "t_learn")}
        total = sum(phases.values())
        lines.append(f"Accepted {rows:,} steps at {rows / max(total, 1e-9):,.1f} steps/s · "
                     f"Stale {sum(event['stale_rows'] for event in metrics):,} · "
                     f"Optimizer steps {metrics[-1]['optimizer_steps']:,}")
        lines.extend(f"{name} {value:.3f} s ({value / max(total, 1e-9):.1%})" for name, value in phases.items())
    if evaluations:
        lines.append("Evaluation (win rate / mean floors cleared)")
        for event in evaluations:
            lines.append(f"  Step {event['steps']:,}, {event.get('weights') or 'no model weights'}, {event['mode']}, "
                         f"{event['episodes']} episodes: {event['win_rate']:.1%} / {event['mean_floor']:.2f}")
    for title, counter in (("Choices", choices), ("Cards played or picked", cards)):
        if counter:
            total = sum(counter.values())
            lines.append(title + " · " + ", ".join(f"{key} {n} ({n/total:.1%})" for key, n in counter.most_common()))
    return "\n".join(lines)
