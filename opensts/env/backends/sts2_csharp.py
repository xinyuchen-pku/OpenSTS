"""Client for a user-supplied Slay the Spire 2 headless C# host."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import selectors
import signal
import struct
import subprocess
from operator import index
from time import monotonic

import numpy as np

from ._stdio import StdioBackend
from .sts2_protocol import STS2Frame, STS2HostError, parse_sts2_frame


@dataclass(frozen=True, slots=True)
class STS2Config:
    game_dir: Path | None = None
    host: Path | None = None
    host_args: tuple[str, ...] = ()
    compact_observation: bool = True
    short_step: bool = True
    creature_cache: bool = True
    map_cache: bool = True
    dotnet: Path | None = None
    dll: Path | None = None
    runtime_manifest: Path | None = None


class STS2CSharpBackend(StdioBackend):
    def __init__(self, config: STS2Config | None = None) -> None:
        config = config or STS2Config()
        if config.dll or config.runtime_manifest or not config.host and os.environ.get("OPENSTS_RUNTIME_MANIFEST"):
            runtime = STS2Runtime.resolve(config.runtime_manifest, config.dotnet, config.dll, config.game_dir)
            super().__init__([*runtime.command, *config.host_args], env=runtime.environment,
                             compact_observation=config.compact_observation, short_step=config.short_step)
            return
        game_dir = config.game_dir or (Path(os.environ["STS2_GAME_DIR"]) if os.environ.get("STS2_GAME_DIR") else None)
        if game_dir is None or not game_dir.expanduser().is_dir():
            raise RuntimeError("Set STS2_GAME_DIR or STS2Config.game_dir to your local Slay the Spire 2 installation")
        game_dir = game_dir.expanduser().resolve()
        host = config.host or (Path(os.environ["OPENSTS_STS2_HOST"]) if os.environ.get("OPENSTS_STS2_HOST") else None)
        if host is None:
            host = next((path for name in ("OpenSTSHost", "OpenSTSHost.exe", "OpenSTSHost.dll")
                         if (path := game_dir / name).is_file()), None)
        elif not host.is_absolute():
            host = host.expanduser()
            if not host.is_file():
                found = shutil.which(str(host))
                host = Path(found) if found else game_dir / host
        if host is None or not host.is_file():
            raise RuntimeError("Supply an OpenSTS-compatible C# host via OPENSTS_STS2_HOST or STS2Config.host. "
                               "The adapter protocol is documented in docs/architecture.md.")
        command = [str(host.absolute()), *config.host_args]
        if host.suffix.lower() == ".dll":
            dotnet = config.dotnet or os.environ.get("STS2_DOTNET") or shutil.which("dotnet")
            if dotnet is None:
                raise RuntimeError("Install the .NET runtime required by your host or supply a self-contained host executable")
            command.insert(0, str(dotnet))
        flags = ("creature_cache", "map_cache", "compact_observation", "short_step")
        env = {f"OPENSTS_{name.upper()}": "1" if getattr(config, name) else "0" for name in flags}
        super().__init__(command, env={"STS2_GAME_DIR": str(game_dir), **env},
                         compact_observation=config.compact_observation, short_step=config.short_step)

    @classmethod
    def open_binary(cls, config=None, binary=None):
        """Open a compact-v3 host for callers that consume STS2Frame arrays."""
        config = config or STS2Config()
        if binary is None:
            binary = STS2BinaryConfig(fast_wire=config.short_step, compact_observation=config.compact_observation,
                                      creature_cache=config.creature_cache, map_cache=config.map_cache)
        runtime = STS2Runtime.resolve(config.runtime_manifest, config.dotnet, config.dll or config.host, config.game_dir)
        return STS2BinaryHost(runtime, binary)


@dataclass(frozen=True, slots=True)
class STS2Runtime:
    dotnet: str
    dll: str
    game_dir: str | None = None
    args: tuple[str, ...] = ()

    @classmethod
    def resolve(cls, manifest=None, dotnet=None, dll=None, game_dir=None):
        manifest = manifest or os.environ.get("OPENSTS_RUNTIME_MANIFEST")
        values = {}
        if manifest:
            path = Path(manifest).expanduser().resolve()
            values = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(values, dict) or any(not isinstance(values.get(key), str) or not values[key]
                                                   for key in ("dotnet", "dll")):
                raise ValueError("Runtime manifest requires nonempty dotnet and dll strings")
            if "game_dir" in values and not isinstance(values["game_dir"], str):
                raise ValueError("Runtime manifest game_dir must be a string")
            if "args" in values and (not isinstance(values["args"], list)
                                     or any(not isinstance(arg, str) for arg in values["args"])):
                raise ValueError("Runtime manifest args must be a list of strings")
            for key in ("dotnet", "dll", "game_dir"):
                if values.get(key):
                    value = Path(values[key]).expanduser()
                    if key == "dotnet" and not (path.parent / value).is_file() and shutil.which(str(value)):
                        values[key] = shutil.which(str(value))
                    else:
                        values[key] = str(path.parent / value)
        executable = dotnet or values.get("dotnet") or os.environ.get("STS2_DOTNET") or "dotnet"
        assembly = dll or values.get("dll") or os.environ.get("OPENSTS_STS2_HOST")
        directory = game_dir or values.get("game_dir") or os.environ.get("STS2_GAME_DIR")
        if not assembly:
            raise ValueError("Supply the STS2 host via --runtime-manifest, --dll, or OPENSTS_STS2_HOST")
        executable = shutil.which(str(Path(executable).expanduser()))
        if not executable:
            raise ValueError("The configured .NET executable is missing or cannot be executed")
        assembly = Path(assembly).expanduser().resolve(strict=True)
        if not assembly.is_file():
            raise ValueError("The configured STS2 host must be a file")
        if directory:
            directory = Path(directory).expanduser().resolve(strict=True)
            if not directory.is_dir():
                raise ValueError("The configured STS2 game directory must be a directory")
        default_args = ("serve",) if assembly.suffix.lower() == ".dll" else ()
        return cls(executable, str(assembly), str(directory) if directory else None,
                   tuple(values.get("args", default_args)))

    @property
    def command(self):
        return self.dotnet, self.dll, *self.args

    @property
    def environment(self):
        env = {"STS2_NO_PERF": "1", "DOTNET_PROCESSOR_COUNT": "1", "DOTNET_GCServer": "0",
               "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
               "DOTNET_TieredPGO": os.environ.get("DOTNET_TieredPGO", "1"),
               "DOTNET_TC_QuickJitForLoops": os.environ.get("DOTNET_TC_QuickJitForLoops", "1")}
        if self.game_dir:
            env["STS2_GAME_DIR"] = self.game_dir
        return env


TURBO_FLAGS = (
    "fast_wire", "direct_pipe", "reuse_observation", "fast_features", "fast_masks", "creature_cache",
    "map_cache", "memo_previews", "memo_loss", "memo_costs", "cache_model_lookup", "fast_piles",
)


@dataclass(frozen=True, slots=True)
class STS2BinaryConfig:
    fast_wire: bool = True
    direct_pipe: bool = True
    reuse_observation: bool = True
    fast_features: bool = True
    fast_masks: bool = True
    creature_cache: bool = True
    map_cache: bool = True
    memo_previews: bool = True
    memo_loss: bool = True
    memo_costs: bool = True
    cache_model_lookup: bool = True
    fast_piles: bool = True
    compact_observation: bool = True
    snapshots: bool = False
    allow_checkpoints: bool = False
    timeout: float = 60.0
    mode: str = "run"
    character: str = "IRONCLAD"
    ascension: int = 10
    fast_reset_reuse: int = 1
    players: int = 1

    def __post_init__(self):
        if type(self.players) is not int or self.players < 1:
            raise ValueError("STS2 players must be a positive integer")
        if type(self.fast_reset_reuse) is not int or self.fast_reset_reuse < 1:
            raise ValueError("STS2 fast_reset_reuse must be a positive integer")
        if not 0 < self.timeout < float("inf"):
            raise ValueError("STS2 request timeout must be positive and finite")
        if any(type(getattr(self, flag)) is not bool for flag in (*TURBO_FLAGS, "compact_observation",
                                                                  "snapshots", "allow_checkpoints")):
            raise ValueError("STS2 switches must be boolean")

    def stock(self):
        return replace(self, **dict.fromkeys(TURBO_FLAGS, False))


class STS2BinaryHost:
    """One request in flight per host. The returned array views own their response buffer."""

    def __init__(self, runtime: STS2Runtime, config: STS2BinaryConfig | None = None):
        self.config = config or STS2BinaryConfig()
        self._options = {key: getattr(self.config, key) for key in (*TURBO_FLAGS, "compact_observation",
                                                                     "snapshots", "allow_checkpoints")}
        env = {**os.environ, **runtime.environment, **{f"STS2_{key.upper()}": str(int(value))
                                                       for key, value in self._options.items()}}
        env["OPENSTS_FAST_RESET_REUSE"] = str(self.config.fast_reset_reuse)
        if self.config.players > 1:
            env["OPENSTS_PLAYERS"] = str(self.config.players)
        self._process = subprocess.Popen(runtime.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         bufsize=0, env=env)
        try:
            os.set_blocking(self.stdout_fd, False)
            os.set_blocking(self.stdin_fd, False)
        except BaseException:
            self.close()
            raise
        self._pending = None
        self._prefix = bytearray(4)
        self._body = None
        self._offset = 0

    @property
    def stdout_fd(self):
        return self._process.stdout.fileno()

    @property
    def stdin_fd(self):
        return self._process.stdin.fileno()

    def send(self, op, **params):
        if self._pending is not None:
            raise RuntimeError("Receive the outstanding STS2 response before sending another request")
        if op == "step" and self.config.fast_wire:
            request = f"s:{index(params['action'])}\n".encode()
        else:
            if op == "reset":
                params = self._options | {"mode": self.config.mode, "character": self.config.character,
                                          "ascension": self.config.ascension} | params
                if self.config.fast_reset_reuse > 1:
                    params["fast_reset_reuse"] = self.config.fast_reset_reuse
                if self.config.players > 1:
                    params["players"] = self.config.players
            request = json.dumps({"op": op, **params}, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        self._deadline = monotonic() + self.config.timeout
        try:
            with memoryview(request) as data:
                sent = 0
                while sent < len(data):
                    try:
                        sent += os.write(self.stdin_fd, data[sent:])
                    except BlockingIOError:
                        with selectors.DefaultSelector() as selector:
                            selector.register(self.stdin_fd, selectors.EVENT_WRITE)
                            if not selector.select(max(0, self._deadline - monotonic())):
                                raise STS2HostError(f"Timed out writing STS2 {op} request")
        except (OSError, STS2HostError) as exc:
            self.close()
            raise STS2HostError(f"Could not send STS2 {op} request: {exc}") from exc
        self._pending = op

    def _receive(self):
        if self._pending is None:
            raise RuntimeError("No outstanding STS2 request")
        while True:
            target = self._prefix if self._body is None else self._body
            try:
                count = os.readv(self.stdout_fd, [memoryview(target)[self._offset:]])
            except BlockingIOError:
                return None
            if count == 0:
                raise STS2HostError(f"Host exited during STS2 {self._pending} response")
            self._offset += count
            if self._offset < len(target):
                continue
            self._offset = 0
            if self._body is not None:
                op = self._pending
                payload, self._body, self._pending = self._body, None, None
                if payload.startswith(b"\xff\xff\xff\xff"):
                    raise STS2HostError(payload[4:].decode("utf-8", "replace"))
                if payload[:1] == b"{" or (op in ("timing", "checkpoint") and payload.lstrip()[:1] == b"{"):
                    return self._json_reply(op, payload)
                return parse_sts2_frame(payload)
            size, = struct.unpack_from("<i", target)
            if not 0 < size <= 64 * 1024 * 1024:
                raise STS2HostError(f"Invalid STS2 response size {size} bytes")
            self._body = bytearray(size)

    @staticmethod
    def _json_reply(op, payload):
        try:
            reply = json.loads(payload)
            if not isinstance(reply, dict):
                raise ValueError("expected an object")
            if "error" in reply:
                raise STS2HostError(str(reply["error"]))
            if op in ("timing", "checkpoint"):
                return reply
            header = np.asarray(reply["header"], dtype="<i4")
            if header.ndim != 1 or not 18 <= len(header) <= 34:
                raise ValueError("invalid observation header")
            extra = reply.get("extra", {})
            if not isinstance(extra, dict):
                raise ValueError("invalid observation metadata")
            n, m = map(int, header[2:4])
            return STS2Frame(np.pad(header, (0, 34 - len(header))),
                             np.asarray(reply["tok_ints"], dtype="<i4").reshape(n, 5),
                             np.asarray(reply["tok_feats"], dtype="<f4").reshape(n, 20),
                             np.asarray(reply.get("tok_priv", np.zeros((n, 2))), dtype="<f4").reshape(n, 2),
                             np.asarray(reply["cand_ints"], dtype="<i4").reshape(m, 5),
                             np.asarray(reply["cand_feats"], dtype="<f4").reshape(m, 12),
                             reply.get("labels"), extra)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise STS2HostError(f"Invalid JSON response to STS2 {op}") from exc

    def recv(self):
        return _receive_hosts({0: self})[0]

    def request(self, op, **params):
        self.send(op, **params)
        return self.recv()

    def reset(self, seed):
        return self.request("reset", seed=seed)

    def step(self, action):
        return self.request("step", action=index(action))

    def timing(self, *, clear=False, observe_phases=False):
        return self.request("timing", clear=clear, observe_phases=observe_phases)

    def checkpoint(self):
        if not self.config.allow_checkpoints:
            raise ValueError("Engine checkpoints are disabled for this host")
        return self.request("checkpoint")

    def rewind(self, snapshot, *, combat=None):
        if not self.config.allow_checkpoints:
            raise ValueError("Engine checkpoints are disabled for this host")
        params = {} if combat is None else {"combat": combat}
        return self.request("rewind", snapshot=snapshot, **params)

    def close(self):
        process = self._process
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdin.close()
        process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _receive_hosts(hosts):
    replies = {}
    with selectors.DefaultSelector() as selector:
        for lane, host in hosts.items():
            selector.register(host.stdout_fd, selectors.EVENT_READ, lane)
        while selector.get_map():
            remaining = min(hosts[key.data]._deadline for key in selector.get_map().values()) - monotonic()
            if remaining <= 0:
                raise STS2HostError("Timed out waiting for STS2 host response")
            for key, _ in selector.select(remaining):
                reply = hosts[key.data]._receive()
                if reply is not None:
                    selector.unregister(key.fd)
                    replies[key.data] = reply
    return replies


class STS2LaneError(STS2HostError):
    """One failed lane and any sibling replies already read by the operation."""

    def __init__(self, lane, message, *, replies=None):
        super().__init__(f"STS2 lane {lane}: {message}")
        self.lane = lane
        self.replies = {} if replies is None else replies


class STS2PipelinedVecEnv:
    def __init__(self, runtime: STS2Runtime, config: STS2BinaryConfig | None = None, num_envs=1):
        if num_envs < 1:
            raise ValueError("At least one STS2 host is required")
        self.runtime, self.config = runtime, config or STS2BinaryConfig()
        self.hosts = []
        self._selector = selectors.DefaultSelector()
        self._pending = {}
        try:
            for _ in range(num_envs):
                self.hosts.append(STS2BinaryHost(self.runtime, self.config))
        except BaseException:
            self.close()
            raise

    def send(self, lane, op, params):
        """Start one operation on an idle lane."""
        if not 0 <= lane < len(self.hosts):
            raise ValueError("Invalid STS2 host lane")
        if lane in self._pending:
            raise RuntimeError("Receive the outstanding response for this STS2 lane")
        host = self.hosts[lane]
        try:
            host.send(op, **params)
            self._selector.register(host.stdout_fd, selectors.EVENT_READ, lane)
        except (STS2HostError, OSError) as exc:
            raise STS2LaneError(lane, str(exc)) from exc
        self._pending[lane] = host

    def _remove_pending(self, lane):
        host = self._pending.pop(lane, None)
        if host is not None:
            self._selector.unregister(host.stdout_fd)

    def respawn_lane(self, lane):
        """Replace one lane, discarding only its outstanding request."""
        if not 0 <= lane < len(self.hosts):
            raise ValueError("Invalid STS2 host lane")
        self._remove_pending(lane)
        try:
            self.hosts[lane].close()
            self.hosts[lane] = STS2BinaryHost(self.runtime, self.config)
        except (STS2HostError, OSError) as exc:
            raise STS2LaneError(lane, f"Could not respawn host: {exc}") from exc

    def poll_ready(self, timeout=None):
        """Return replies or raise STS2LaneError with any replies already read."""
        if not self._pending:
            return {}
        until = float("inf") if timeout is None else monotonic() + max(0, timeout)
        while True:
            now = monotonic()
            deadline = min(host._deadline for host in self._pending.values())
            replies = {}
            for key, _ in self._selector.select(max(0, min(until, deadline) - now)):
                try:
                    reply = self._pending[key.data]._receive()
                except (STS2HostError, OSError) as exc:
                    self._remove_pending(key.data)
                    raise STS2LaneError(key.data, str(exc), replies=replies) from exc
                if reply is not None:
                    self._remove_pending(key.data)
                    replies[key.data] = reply
            # Poll before checking deadlines because a reply may already be
            # queued when a collector resumes after a learner update.
            now = monotonic()
            for lane, host in self._pending.items():
                if now >= host._deadline:
                    self._remove_pending(lane)
                    raise STS2LaneError(lane, "Timed out waiting for STS2 host response", replies=replies)
            if replies or now >= until:
                return replies

    def exchange(self, requests):
        """Send a batch and wait for all its replies."""
        if self._pending:
            raise RuntimeError("Drain outstanding STS2 responses before a synchronous exchange")
        if any(not 0 <= lane < len(self.hosts) for lane in requests):
            raise ValueError("Invalid STS2 host lane")
        for lane, (op, params) in requests.items():
            self.send(lane, op, params)
        replies = {}
        try:
            while self._pending:
                replies.update(self.poll_ready())
        except STS2LaneError as exc:
            exc.replies = replies | exc.replies
            raise
        return replies

    def reset(self, seeds):
        if len(seeds) != len(self.hosts):
            raise ValueError("Supply one STS2 seed per host")
        result = self.exchange({i: ("reset", {"seed": seed}) for i, seed in enumerate(seeds)})
        return [result[i] for i in range(len(seeds))]

    def step(self, actions):
        if len(actions) != len(self.hosts):
            raise ValueError("Supply one STS2 action per host")
        result = self.exchange({i: ("step", {"action": index(action)}) for i, action in enumerate(actions)})
        return [result[i] for i in range(len(actions))]

    def close(self):
        self._selector.close()
        self._pending.clear()
        for host in self.hosts:
            host.close()
        self.hosts.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
