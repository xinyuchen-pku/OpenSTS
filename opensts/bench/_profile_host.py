"""Local synthetic subprocess for measuring the stdio vector transport."""

import json
import sys
from time import sleep

from ..env.backends.sandbox import SandboxBackend
from ..env.protocol import encode_observation
from ..env.types import SeedConfig


def main() -> None:
    delay = float(sys.argv[1])
    env = SandboxBackend(rng="splitmix64")
    for line in sys.stdin.buffer:
        request = {"op": "step", "action": int(line[2:])} if line.startswith(b"s ") else json.loads(line)
        meta, frame = {}, b""
        match request["op"]:
            case "capabilities":
                meta = {"schema_version": 1, "compact_observation": True}
            case "reset":
                frame = encode_observation(env.reset(SeedConfig(**request["seeds"])))
            case "step":
                if delay:
                    sleep(delay)
                result = env.step(request["action"])
                meta = {"reward": result.reward, "terminated": result.terminated,
                        "truncated": result.truncated, "info": result.info}
                frame = encode_observation(result.obs)
        sys.stdout.buffer.write(json.dumps(meta).encode() + b"\n" + frame)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
