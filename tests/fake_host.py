"""Synthetic engine process fixture. It implements the public OpenSTS wire contract."""

import json
import sys

from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.protocol import encode_error, encode_observation
from opensts.env.types import SeedConfig


def main() -> None:
    env = SandboxBackend()
    snapshots = {}
    bad_guard = "--bad-guard" in sys.argv
    for request in sys.stdin.buffer:
        if request.startswith(b"s "):
            parsed = {"op": "step", "action": int(request[2:])}
        else:
            parsed = json.loads(request)
        meta, frame = {}, b""
        match parsed["op"]:
            case "capabilities":
                meta = {"schema_version": 1, "checkpoint": True, "rewind": True, "reseed": True,
                        "replay": True, "compact_observation": True}
            case "reset":
                if parsed["seeds"]["scenario_seed"] == -1:
                    frame = encode_error("unsupported fixture seed")
                else:
                    obs = env.reset(SeedConfig(**parsed["seeds"]))
                    snapshots.clear()
                    frame = encode_observation(obs)
            case "step":
                result = env.step(parsed["action"])
                meta = {"reward": result.reward, "terminated": result.terminated,
                        "truncated": result.truncated, "info": result.info}
                frame = encode_observation(result.obs)
            case "checkpoint":
                snapshot = env.checkpoint()
                snapshots[len(snapshots)] = snapshot
                meta = {"handle": len(snapshots) - 1, "decision_count": snapshot.step_id + bad_guard}
            case "rewind":
                frame = encode_observation(env.rewind(snapshots[parsed["handle"]]))
            case "reseed":
                env.reseed(parsed["hidden_seed"])
                frame = encode_observation(env.observe())
        sys.stdout.buffer.write(json.dumps(meta).encode() + b"\n" + frame)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
