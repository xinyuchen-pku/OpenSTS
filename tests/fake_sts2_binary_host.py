"""No-dependency compact STS2 fixture. Run with the Python interpreter as dotnet."""

import json
import os
from pathlib import Path
import struct
import sys
import time


PLAYER_SNAPSHOT = '{"step":0}'


def frame(version, *, step=0, terminal=False, win=False, snapshots=False, extra=None, on_map=False):
    header = [0] * (34 if version >= 19 else {14: 24, 15: 26, 16: 28, 17: 30, 18: 32}.get(version, 18))
    count = 0 if terminal else 3
    header[:16] = [version, 4, 3, count, terminal, win, 2 if win else 1, 7 + step, 11, 15, 25, not terminal and not on_map,
                   int(win), step, 0, 0]
    integers = [4, -1, 1, 0, 0, 2, 9000, 3, 1, 0, 1, 2, 3, 0, 0]
    token_feats = [float(i) / 20 for i in range(60)]
    private = [0.25] * 6
    candidates = [1, 0, 1, -9, 0, 2, 1, -7, 5000, 0, 1, 0, 1, 4, 0][:count * 5]
    width = 8 if version <= 18 else 12
    features = [0.5] * (count * width)
    if extra is None:
        extra = {"snapshot": PLAYER_SNAPSHOT, "combat": {"room": "Boss"}} if snapshots and not step else {}
    labels = json.dumps(["first", "second", "third"] if count else []).encode()
    metadata = json.dumps(extra).encode()
    data = struct.pack(f"<{len(header)}i15i60f6f{len(candidates)}i{len(features)}f", *header, *integers,
                       *token_feats, *private, *candidates, *features)
    return data + struct.pack("<i", len(labels)) + labels + struct.pack("<i", len(metadata)) + metadata


def full_observation(payload):
    header = struct.unpack_from("<34i", payload)
    n, m = header[2:4]
    offset = 34 * 4
    result = {"header": header}
    for name, dtype, size in (("tok_ints", "i", 5 * n), ("tok_feats", "f", 20 * n),
                              ("tok_priv", "f", 2 * n), ("cand_ints", "i", 5 * m), ("cand_feats", "f", 12 * m)):
        result[name] = struct.unpack_from(f"<{size}{dtype}", payload, offset)
        offset += size * 4
    for name in ("labels", "extra"):
        length, = struct.unpack_from("<i", payload, offset)
        offset += 4
        result[name] = json.loads(payload[offset:offset + length])
        offset += length
    return result


def send(payload):
    if isinstance(payload, dict):
        payload = json.dumps(payload).encode()
    data = struct.pack("<i", len(payload)) + payload
    if os.getenv("FAKE_STS2_SPLIT"):
        for start, end in ((0, 1), (1, 7), (7, len(data))):
            sys.stdout.buffer.write(data[start:end])
            sys.stdout.buffer.flush()
            time.sleep(0.001)
    else:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()


def main():
    step = 0
    reset = {}
    previous_short = False
    practice = False
    for line in sys.stdin.buffer:
        short = line.startswith(b"s:")
        request = {"op": "step", "action": int(line[2:])} if short else json.loads(line)
        op = request["op"]
        if op == "reset":
            step, reset = 0, request
            practice = request["mode"] == "combat"
            spec = request.get("spec", {})
            if practice and (spec.get("player_snapshot") != PLAYER_SNAPSHOT
                             or spec.get("room") not in ("Boss", "Elite")
                             or not isinstance(spec.get("character"), str)
                             or type(spec.get("ascension")) is not int
                             or not isinstance(spec.get("seed"), str)):
                send(b"\xff\xff\xff\xffinvalid combat spec")
                continue
            if not practice and str(request.get("seed", "")).startswith("slow"):
                gate = Path(os.environ["FAKE_STS2_RESET_GATE"])
                deadline = time.monotonic() + 5
                while not gate.exists() and time.monotonic() < deadline:
                    time.sleep(0.001)
                if not gate.exists():
                    send(b"\xff\xff\xff\xffslow reset did not receive its test signal")
                    continue
        elif op == "step":
            if not 0 <= request["action"] < 3:
                send(b"\xff\xff\xff\xffillegal action")
                continue
            if os.getenv("FAKE_STS2_DELAY"):
                time.sleep(float(os.environ["FAKE_STS2_DELAY"]))
            step += 1
        elif op == "timing":
            send({"short": previous_short, "observe_phases": request["observe_phases"], "clear": request["clear"],
                  "reset": reset, "environment": {key: os.getenv(key) for key in ("STS2_CREATURE_CACHE",
                      "STS2_MAP_CACHE", "STS2_GAME_DIR", "STS2_NO_PERF", "DOTNET_PROCESSOR_COUNT",
                      "DOTNET_GCServer", "DOTNET_CLI_TELEMETRY_OPTOUT", "DOTNET_TieredPGO",
                      "DOTNET_TC_QuickJitForLoops", "OPENSTS_FAST_RESET_REUSE")}})
            continue
        elif op == "checkpoint":
            send({"step": step})
            continue
        elif op == "rewind":
            step = request["snapshot"]["step"]
            if "combat" in request:
                send(b"\xff\xff\xff\xffcombat practice requires reset")
                continue
        else:
            send(b"\xff\xff\xff\xffunknown operation")
            continue
        previous_short = short
        terminal = step == 4
        win = terminal and (practice or str(reset.get("seed")).endswith(("0", "2", "4", "6", "8")))
        on_map = step == 0 and not practice and not os.getenv("FAKE_STS2_SINGLE_FRAME")
        extra = {}
        if reset.get("snapshots") and not practice:
            if step == 0:
                extra["snapshot"] = PLAYER_SNAPSHOT
            if step == int(not os.getenv("FAKE_STS2_SINGLE_FRAME")):
                extra["combat"] = {"room": "Boss", "encounter": "fixture", "act": 0, "floor": 7 + step}
        payload = frame(23, step=step, terminal=terminal, win=win, extra=extra, on_map=on_map)
        send(payload if reset.get("compact_observation", True) else full_observation(payload))


if __name__ == "__main__":
    main()
