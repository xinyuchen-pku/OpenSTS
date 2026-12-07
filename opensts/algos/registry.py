"""Discover native algorithm components by their role in a training or evaluation pipeline."""

from dataclasses import dataclass
from enum import Enum

from .bc import BehaviorCloningLearner
from .masked_ppo import MaskedPPOTrainer
from .search import AnytimeFrontierSearch, ValueGuidedRolloutSearch
from .search_pool import WarmSearchPool
from .teacher_replay import TeacherReplayBuffer
from .vtrace_impala import VTraceLearner


class AlgorithmFamily(str, Enum):
    ON_POLICY = "on_policy"
    OFF_POLICY = "off_policy"
    SEARCH_HYBRID = "search_hybrid"
    IMITATION_LLM = "imitation_llm"


class EvaluationTrack(str, Enum):
    ZERO_SEARCH_GREEDY = "zero_search_greedy"
    TEST_TIME_SEARCH = "test_time_search"
    PURE_SOLVER = "pure_solver"
    LLM_AGENT = "llm_agent"


@dataclass(frozen=True, slots=True)
class AlgorithmEntry:
    name: str
    family: AlgorithmFamily
    implementation: type
    description: str


ALGORITHM_REGISTRY: dict[str, AlgorithmEntry] = {
    entry.name: entry for entry in (
        AlgorithmEntry("masked_ppo", AlgorithmFamily.ON_POLICY, MaskedPPOTrainer,
                       "Proximal policy optimization with legal-action masking"),
        AlgorithmEntry("vtrace_impala", AlgorithmFamily.OFF_POLICY, VTraceLearner,
                       "V-trace correction for asynchronously collected trajectories"),
        AlgorithmEntry("value_guided_rollout", AlgorithmFamily.SEARCH_HYBRID, ValueGuidedRolloutSearch,
                       "Budgeted rollouts with policy and value guidance"),
        AlgorithmEntry("anytime_frontier", AlgorithmFamily.SEARCH_HYBRID, AnytimeFrontierSearch,
                       "Incremental budgeted search over candidate decisions"),
        AlgorithmEntry("warm_search_pool", AlgorithmFamily.SEARCH_HYBRID, WarmSearchPool,
                       "Parallel search with reusable simulator state"),
        AlgorithmEntry("behavior_cloning", AlgorithmFamily.IMITATION_LLM, BehaviorCloningLearner,
                       "Supervised warm-start from legal expert decisions"),
        AlgorithmEntry("teacher_replay", AlgorithmFamily.IMITATION_LLM, TeacherReplayBuffer,
                       "Auxiliary training data from teacher preferences"),
    )
}


def list_algorithms(family: AlgorithmFamily | None = None) -> tuple[AlgorithmEntry, ...]:
    return tuple(entry for entry in ALGORITHM_REGISTRY.values() if family is None or entry.family == family)
