"""Shared subprocess transport for compatible local simulator hosts."""

from dataclasses import asdict
import json
import os
from operator import index
from pathlib import Path
import selectors
import struct
import subprocess
from typing import Any, Mapping, Sequence

from ..base import EnvBackend
from ..protocol import (ERROR_PREFIX, MAX_PAYLOAD, ProtocolError, RemoteError, SCHEMA_VERSION,
                        _decode_error, _decode_payload)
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
        self._pending: tuple[str, bool] | None = None
        self._input = bytearray()
        self._metadata: dict[str, Any] | None = None
        try:
            os.set_blocking(self.stdout_fd, False)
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

    @property
    def stdout_fd(self) -> int:
        stdout = self._process.stdout
        if stdout is None or stdout.closed:
            raise RuntimeError("Host connection is closed")
        return stdout.fileno()

    def _send(self, operation: str, *, observation: bool = False, wire: bytes | None = None,
              **params: Any) -> None:
        if self._pending is not None:
            raise RuntimeError("Receive the pending host response before sending another request")
        stdin = self._process.stdin
        if stdin is None or stdin.closed:
            raise RuntimeError("Host connection is closed")
        request = wire if wire is not None else json.dumps({"op": operation, **params}, separators=(",", ":")).encode()
        try:
            stdin.write(request + b"\n")
            stdin.flush()
        except OSError as error:
            self.close()
            raise ProtocolError(f"Host connection failed during {operation}") from error
        self._pending = (operation, observation)

    def _parse_reply(self, observation: bool) -> tuple[dict[str, Any], Observation | None] | None:
        if self._metadata is None:
            newline = self._input.find(b"\n")
            if newline >= _MAX_METADATA or (newline < 0 and len(self._input) >= _MAX_METADATA):
                raise ProtocolError("Missing or oversized host metadata line")
            if newline < 0:
                return None
            reply = json.loads(self._input[:newline])
            del self._input[:newline + 1]
            if not isinstance(reply, dict):
                raise ProtocolError("Host metadata must be a JSON object")
            if "error" in reply:
                raise RemoteError(str(reply["error"]))
            self._metadata = reply
        if not observation:
            if self._input:
                raise ProtocolError("Trailing bytes after host metadata")
            return self._metadata, None
        if len(self._input) < 4:
            return None
        size, = struct.unpack_from("<I", self._input)
        is_error = size == ERROR_PREFIX
        offset = 8 if is_error else 4
        if is_error:
            if len(self._input) < offset:
                return None
            size, = struct.unpack_from("<I", self._input, 4)
        if size > MAX_PAYLOAD:
            raise ProtocolError("Observation frame exceeds the 16 MiB limit")
        if len(self._input) < offset + size:
            return None
        if len(self._input) != offset + size:
            raise ProtocolError("Trailing bytes after host observation frame")
        with memoryview(self._input) as buffer:
            payload = bytes(buffer[offset:])
        self._input.clear()
        if is_error:
            raise RemoteError(_decode_error(payload))
        return self._metadata, _decode_payload(payload)

    def _recv(self, operation: str, *, block: bool) -> tuple[dict[str, Any], Observation | None] | None:
        if self._pending is None or self._pending[0] != operation:
            raise RuntimeError(f"No pending host {operation} request")
        try:
            while True:
                reply = self._parse_reply(self._pending[1])
                if reply is not None:
                    self._pending = self._metadata = None
                    return reply
                try:
                    chunk = os.read(self.stdout_fd, 65536)
                except BlockingIOError:
                    if not block:
                        return None
                    with selectors.DefaultSelector() as selector:
                        selector.register(self.stdout_fd, selectors.EVENT_READ)
                        selector.select()
                    continue
                if not chunk:
                    raise ProtocolError("Unexpected end of host response")
                self._input.extend(chunk)
        except RemoteError:
            self._pending = self._metadata = None
            raise
        except (OSError, UnicodeError, ValueError) as error:
            self.close()
            if isinstance(error, ProtocolError):
                raise
            raise ProtocolError(f"Host connection failed during {operation}") from error

    def _request(self, operation: str, *, observation: bool = False, wire: bytes | None = None,
                 **params: Any) -> tuple[dict[str, Any], Observation | None]:
        self._send(operation, observation=observation, wire=wire, **params)
        reply = self._recv(operation, block=True)
        assert reply is not None
        return reply

    def _update(self, obs: Observation | None, expected_step: int | None = None) -> Observation:
        if obs is None or (expected_step is not None and obs.step_id != expected_step):
            self.close()
            raise ProtocolError("Host returned an unexpected decision ID")
        self._obs = obs
        return obs

    def reset(self, seeds: SeedConfig) -> Observation:
        self.send_reset(seeds)
        obs = self.recv_reset()
        assert obs is not None
        return obs

    def send_reset(self, seeds: SeedConfig) -> None:
        self._send("reset", observation=True, seeds=asdict(seeds),
                   compact_observation=self._compact and self.capabilities.compact_observation)

    def recv_reset(self, *, block: bool = True) -> Observation | None:
        reply = self._recv("reset", block=block)
        if reply is None:
            return None
        self._episode += 1
        return self._update(reply[1], 0)

    def observe(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("Reset the host before use")
        return self._obs

    def step(self, action: int) -> StepResult:
        self.send_step(action)
        result = self.recv_step()
        assert result is not None
        return result

    def send_step(self, action: int) -> None:
        previous = self.observe()
        try:
            action = index(action)
        except TypeError as error:
            raise ValueError("Host action must be an integer candidate index") from error
        if not 0 <= action < len(previous.legal_mask) or not previous.legal_mask[action]:
            raise ValueError(f"Illegal host action: {action}")
        wire = f"s {action}".encode() if self._short_step else None
        self._send("step", observation=True, wire=wire, action=int(action))

    def recv_step(self, *, block: bool = True) -> StepResult | None:
        reply = self._recv("step", block=block)
        if reply is None:
            return None
        meta, obs = reply
        previous = self.observe()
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
        self._pending = self._metadata = None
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
