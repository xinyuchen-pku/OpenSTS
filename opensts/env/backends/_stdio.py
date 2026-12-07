"""Shared subprocess transport for compatible local simulator hosts."""

from dataclasses import asdict
import json
import os
from operator import index
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from ..base import EnvBackend
from ..protocol import ProtocolError, RemoteError, SCHEMA_VERSION, read_observation
from ..types import BackendCapabilities, Observation, SeedConfig, StateSnapshot, StepResult

_MAX_METADATA = 64 * 1024


class StdioBackend(EnvBackend):
    """One request at a time over a child process's binary stdin and stdout."""

    def __init__(self, command: Sequence[str], *, env: Mapping[str, str] | None = None,
                 compact_observation: bool = True, short_step: bool = True) -> None:
        if not command:
            raise ValueError("Provide a compatible host executable")
        self._owner = object()
        self._episode = 0
        self._obs: Observation | None = None
        self._compact = compact_observation
        self._short_step = short_step
        try:
            self._process = subprocess.Popen(list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             env=None if env is None else {**os.environ, **env})
        except OSError as error:
            raise RuntimeError(f"Could not start local host {Path(command[0]).name!r}: {error.strerror}") from error
        try:
            reply, _ = self._request("capabilities", schema_version=SCHEMA_VERSION)
            flags = ("checkpoint", "rewind", "replay", "reseed", "compact_observation")
            if type(reply.get("schema_version")) is not int or any(
                key in reply and type(reply[key]) is not bool for key in flags
            ):
                raise ProtocolError("Invalid host capabilities")
            self._capabilities = BackendCapabilities(reply["schema_version"], **{k: reply.get(k, False) for k in flags})
            if self.capabilities.schema_version != SCHEMA_VERSION:
                raise ProtocolError(f"Host must support observation schema {SCHEMA_VERSION}")
            if self.capabilities.replay and not (self.capabilities.checkpoint and self.capabilities.rewind):
                raise ProtocolError("Replay capability requires checkpoint and rewind")
        except BaseException:
            self.close()
            raise

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    def _request(self, operation: str, *, observation: bool = False,
                 wire: bytes | None = None, **params: Any) -> tuple[dict[str, Any], Observation | None]:
        stdin, stdout = self._process.stdin, self._process.stdout
        if stdin is None or stdout is None or stdin.closed:
            raise RuntimeError("Host connection is closed")
        request = wire if wire is not None else json.dumps({"op": operation, **params}, separators=(",", ":")).encode()
        try:
            stdin.write(request + b"\n")
            stdin.flush()
            line = stdout.readline(_MAX_METADATA + 1)
            if not line.endswith(b"\n") or len(line) > _MAX_METADATA:
                raise ProtocolError("Missing or oversized host metadata line")
            reply = json.loads(line)
            if not isinstance(reply, dict):
                raise ProtocolError("Host metadata must be a JSON object")
            if "error" in reply:
                raise RemoteError(str(reply["error"]))
            return reply, read_observation(stdout) if observation else None
        except RemoteError:
            raise
        except (OSError, UnicodeError, ValueError) as error:
            self.close()
            if isinstance(error, ProtocolError):
                raise
            raise ProtocolError(f"Host connection failed during {operation}") from error

    def _update(self, obs: Observation | None, expected_step: int | None = None) -> Observation:
        if obs is None or (expected_step is not None and obs.step_id != expected_step):
            self.close()
            raise ProtocolError("Host returned an unexpected decision ID")
        self._obs = obs
        return obs

    def reset(self, seeds: SeedConfig) -> Observation:
        _, obs = self._request("reset", observation=True, seeds=asdict(seeds),
                               compact_observation=self._compact and self.capabilities.compact_observation)
        self._episode += 1
        return self._update(obs, 0)

    def observe(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("Reset the host before use")
        return self._obs

    def step(self, action: int) -> StepResult:
        previous = self.observe()
        try:
            action = index(action)
        except TypeError as error:
            raise ValueError("Host action must be an integer candidate index") from error
        if not 0 <= action < len(previous.legal_mask) or not previous.legal_mask[action]:
            raise ValueError(f"Illegal host action: {action}")
        wire = f"s {action}".encode() if self._short_step else None
        meta, obs = self._request("step", observation=True, wire=wire, action=int(action))
        try:
            reward = meta["reward"]
            terminated, truncated = meta["terminated"], meta["truncated"]
            info = meta.get("info", {})
            if (type(reward) not in (float, int) or not -float("inf") < reward < float("inf")
                    or type(terminated) is not bool or type(truncated) is not bool or not isinstance(info, dict)
                    or any(type(value) not in (str, int, float, bool, type(None)) for value in info.values())):
                raise ValueError("Invalid result fields")
        except (KeyError, ValueError) as error:
            self.close()
            raise ProtocolError("Invalid host step metadata") from error
        return StepResult(self._update(obs, previous.step_id + 1), float(reward), terminated, truncated, info)

    def checkpoint(self) -> StateSnapshot:
        if not self.capabilities.checkpoint:
            return super().checkpoint()
        step = self.observe().step_id
        reply, _ = self._request("checkpoint", decision_count=step)
        handle = reply.get("handle")
        if type(handle) not in (str, int) or reply.get("decision_count") != step:
            self.close()
            raise ProtocolError("Host checkpoint did not match the current decision count")
        return StateSnapshot((self._owner, self._episode, handle, step), step)

    def rewind(self, snapshot: StateSnapshot) -> Observation:
        if not self.capabilities.rewind:
            return super().rewind(snapshot)
        payload = snapshot.payload
        if (not isinstance(payload, tuple) or len(payload) != 4 or payload[0] is not self._owner
                or payload[1] != self._episode or payload[3] != snapshot.step_id):
            raise ValueError("Snapshot does not match this host episode and decision count")
        _, obs = self._request("rewind", observation=True, handle=payload[2], decision_count=snapshot.step_id)
        return self._update(obs, snapshot.step_id)

    def reseed(self, hidden_seed: int) -> None:
        if not self.capabilities.reseed:
            return super().reseed(hidden_seed)
        step = self.observe().step_id
        _, obs = self._request("reseed", observation=True, hidden_seed=hidden_seed)
        self._update(obs, step)

    def close(self) -> None:
        process = self._process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()
