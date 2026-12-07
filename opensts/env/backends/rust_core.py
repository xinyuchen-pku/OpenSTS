"""Native simulator process adapter and reproducible equivalence measurements."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import Callable, Sequence, TypeVar

from ..base import EnvBackend
from ..protocol import encode_observation
from ..types import Observation, ReplaySpec, SeedConfig, StepResult
from ._stdio import StdioBackend


class RustCoreBackend(StdioBackend):
    """Connect to any Rust, C++, or other executable implementing OpenSTS stdio."""


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class EquivalenceReport:
    decisions: int
    digests: tuple[str, ...]
    outcomes: tuple[tuple[float, bool, bool, object, object], ...]
    timings: dict[str, dict[str, float]]


class ReplayEquivalenceHarness:
    @staticmethod
    def digest(obs: Observation) -> str:
        return sha256(encode_observation(obs)).hexdigest()

    def verify(self, a: EnvBackend, b: EnvBackend, seeds: SeedConfig, actions: Sequence[int],
               *, capture_every: int = 4) -> EquivalenceReport:
        if capture_every < 1:
            raise ValueError("Capture interval must be positive")
        first = self._run(a, seeds, tuple(actions), capture_every)
        second = self._run(b, seeds, tuple(actions), capture_every)
        for step, (left, right) in enumerate(zip(first[0], second[0], strict=True)):
            if left != right:
                raise AssertionError(f"Observation mismatch at decision {step}: {left} vs {right}")
        for step, (left, right) in enumerate(zip(first[1], second[1], strict=True), 1):
            if left != right:
                raise AssertionError(f"Outcome mismatch after decision {step}: {left} vs {right}")
        return EquivalenceReport(len(actions), first[0], first[1], {"a": first[2], "b": second[2]})

    def _run(self, env: EnvBackend, seeds: SeedConfig, tape: tuple[int, ...], capture_every: int
             ) -> tuple[tuple[str, ...], tuple[tuple[float, bool, bool, object, object], ...], dict[str, float]]:
        times = dict.fromkeys(("transition", "observe", "capture", "restore", "replay", "backend_replay"), 0.0)

        def timed(phase: str, call: Callable[[], T]) -> T:
            start = perf_counter()
            result = call()
            times[phase] += perf_counter() - start
            return result

        env.reset(seeds)
        digests = [self.digest(timed("observe", env.observe))]
        outcomes: list[tuple[float, bool, bool, object, object]] = []
        checkpoints = []
        caps = env.capabilities
        for index, action in enumerate(tape):
            if caps.checkpoint and caps.rewind and index % capture_every == 0:
                checkpoints.append((index, timed("capture", env.checkpoint)))
            result: StepResult = timed("transition", lambda: env.step(action))
            digest = self.digest(timed("observe", env.observe))
            if digest != self.digest(result.obs):
                raise AssertionError(f"step() and observe() disagree after decision {index + 1}")
            digests.append(digest)
            outcomes.append((result.reward, result.terminated, result.truncated,
                             result.info.get("win"), result.info.get("floor")))
        for index, snapshot in checkpoints:
            obs = timed("restore", lambda: env.rewind(snapshot))
            if self.digest(obs) != digests[index]:
                raise AssertionError(f"Restore mismatch at decision {index}")
            for cursor in range(index, min(index + capture_every, len(tape))):
                action = tape[cursor]
                result = timed("replay", lambda: env.step(action))
                if self.digest(result.obs) != digests[cursor + 1] or (
                    result.reward, result.terminated, result.truncated, result.info.get("win"), result.info.get("floor")
                ) != outcomes[cursor]:
                    raise AssertionError(f"Replay mismatch after decision {cursor + 1}")
            if caps.replay:
                end = min(index + capture_every, len(tape))
                obs = timed("backend_replay", lambda: env.replay(ReplaySpec(snapshot, tape[index:end])))
                if self.digest(obs) != digests[end]:
                    raise AssertionError(f"Backend replay mismatch at decision {end}")
        return tuple(digests), tuple(outcomes), times
