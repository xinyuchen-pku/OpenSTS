"""Original, deterministic deckbuilding environment for smoke tests and research."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import IntEnum
import random
from typing import Literal

import numpy as np

from ..base import EnvBackend
from ..types import BackendCapabilities, InfoValue, Observation, SeedConfig, StateSnapshot, StepResult

Tier = Literal["tier1", "tier2", "tier3"]
FLOORS: dict[Tier, int] = {"tier1": 1, "tier2": 5, "tier3": 15}


class Action(IntEnum):
    END = 0
    CARD = 1
    POTION = 2
    REWARD = 3
    SKIP = 4
    REST = 5
    UPGRADE = 6


@dataclass(frozen=True, slots=True)
class Card:
    name: str
    cost: int
    attack: int = 0
    block: int = 0
    vulnerable: int = 0
    weak: int = 0
    draw: int = 0
    power: int = 0
    exhaust: bool = False


CARDS = (
    Card("Copper Arc", 1, attack=6),
    Card("Bastion Weave", 1, block=7),
    Card("Open Seam", 1, attack=4, vulnerable=2),
    Card("Ash Lattice", 1, block=4, weak=2),
    Card("Pulse Relay", 0, draw=2, exhaust=True),
    Card("Heat Engine", 1, power=2, exhaust=True),
    Card("Glass Lance", 2, attack=15),
    Card("Mirror Guard", 1, block=9, draw=1),
    Card("Spark Knot", 0, attack=4, exhaust=True),
    Card("Tempered Arc", 1, attack=9),
)


class _SplitMix64:
    """Explicit unsigned 64-bit random stream shared with the C++ sandbox."""

    _mask = (1 << 64) - 1

    def __init__(self) -> None:
        self.state = 0

    def seed(self, seed: int) -> None:
        self.state = seed & self._mask

    def getstate(self) -> int:
        return self.state

    def setstate(self, state: int) -> None:
        self.state = state

    def randrange(self, stop: int) -> int:
        # Reject the incomplete prefix of the 64-bit range before reducing modulo stop.
        threshold = (1 << 64) % stop
        while True:
            self.state = (self.state + 0x9E3779B97F4A7C15) & self._mask
            z = self.state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self._mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self._mask
            z ^= z >> 31
            if z >= threshold:
                return z % stop

    def shuffle(self, items: list[int]) -> None:
        for index in range(len(items) - 1, 0, -1):
            other = self.randrange(index + 1)
            items[index], items[other] = items[other], items[index]

    def sample(self, items: list[int], count: int) -> list[int]:
        pool = items.copy()
        for index in range(count):
            other = index + self.randrange(len(pool) - index)
            pool[index], pool[other] = pool[other], pool[index]
        return pool[:count]


@dataclass(slots=True)
class _State:
    hp: int = 34
    enemy_hp: int = 0
    enemy_max: int = 0
    attack_base: int = 0
    enemy_guard: int = 0
    energy: int = 3
    block: int = 0
    weak: int = 0
    vulnerable: int = 0
    power: int = 0
    potions: int = 1
    relics: int = 0
    floor: int = 1
    cleared: int = 0
    turn: int = 1
    step: int = 0
    phase: str = "combat"
    deck: list[int] = field(default_factory=lambda: [0, 0, 0, 1, 1, 2, 3, 4])
    hand: list[int] = field(default_factory=list)
    draw: list[int] = field(default_factory=list)
    discard: list[int] = field(default_factory=list)
    offers: list[int] = field(default_factory=list)
    terminated: bool = False
    truncated: bool = False


class SandboxBackend(EnvBackend):
    """One fight, a five-fight sprint, or a three-act run of 15 fights."""

    entity_features = 12
    candidate_features = 22
    context_features = 10
    private_features = 2
    max_entities = 12
    max_candidates = 12
    max_hp = 34

    def __init__(self, tier: Tier = "tier1", *, stratum: int | None = None, max_steps: int = 600,
                 rng: Literal["python", "splitmix64"] = "python") -> None:
        if tier not in FLOORS or stratum not in (None, 0, 1, 2) or max_steps <= 0 or rng not in ("python", "splitmix64"):
            raise ValueError("Invalid sandbox tier, stratum or decision limit")
        self.tier, self.stratum, self.max_steps = tier, stratum, max_steps
        self._state: _State | None = None
        self._observation: Observation | None = None
        rng_type = _SplitMix64 if rng == "splitmix64" else random.Random
        self._scenario = rng_type()
        self._draw_rng = rng_type()
        self._owner = object()
        self._profile = 0

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(checkpoint=True, rewind=True, replay=True, reseed=True, compact_observation=True)

    @property
    def state(self) -> _State:
        if self._state is None:
            raise RuntimeError("Reset the sandbox before use")
        return self._state

    def reset(self, seeds: SeedConfig) -> Observation:
        self._scenario.seed(seeds.scenario_seed)
        self._draw_rng.seed(seeds.scenario_seed ^ 0x5A9E2D)
        self._profile = self._scenario.randrange(3) if self.stratum is None else self.stratum
        self._state = _State()
        self._start_combat()
        return self.observe()

    def _start_combat(self) -> None:
        s = self.state
        boss = self._profile == 2 if self.tier == "tier1" else s.floor % 5 == 0
        act = (s.floor - 1) // 5
        s.enemy_max = 24 + 3 * self._profile + (7 if boss else 0) + 3 * act + self._scenario.randrange(4)
        s.enemy_hp = s.enemy_max
        s.attack_base = 9 + self._profile + (2 if boss else 0) + act
        s.energy, s.turn = 3, 1
        s.block = 2 * s.relics
        s.enemy_guard = s.weak = s.vulnerable = s.power = 0
        s.hand, s.discard, s.draw = [], [], s.deck.copy()
        s.phase = "combat"
        self._draw_rng.shuffle(s.draw)
        self._draw_cards(4)
        self._observation = None

    def _draw_cards(self, count: int) -> None:
        s = self.state
        for _ in range(min(count, 10 - len(s.hand))):
            if not s.draw:
                if not s.discard:
                    break
                s.draw, s.discard = s.discard, []
                self._draw_rng.shuffle(s.draw)
            s.hand.append(s.draw.pop())

    def _intent(self) -> int:
        s = self.state
        strength = s.attack_base + (s.turn % 3 == 0) * 3
        return strength * 3 // 4 if s.weak > 0 else strength

    def observe(self) -> Observation:
        if self._observation is not None:
            return self._observation
        s = self.state
        entities = np.zeros((self.max_entities, self.entity_features), np.float32)
        candidates = np.zeros((self.max_candidates, self.candidate_features), np.float32)
        legal = np.zeros(self.max_candidates, np.bool_)
        intent = self._intent()
        entities[0, :7] = (1, s.hp / self.max_hp, s.energy / 3, s.block / 20, s.power / 10, s.potions / 3, s.relics / 3)
        entities[1, :7] = (2, s.enemy_hp / max(1, s.enemy_max), intent / 20, s.weak / 3,
                           s.vulnerable / 3, s.enemy_guard / 10, s.enemy_hp / 40)

        def add(index: int, action: Action, reference: int = -1, card_id: int | None = None) -> None:
            row = candidates[index]
            row[0] = reference
            row[1 + action] = 1
            legal[index] = True
            if card_id is not None:
                card = CARDS[card_id]
                attack = card.attack + s.power if card.attack else 0
                if s.vulnerable:
                    attack = attack * 3 // 2
                damage = max(0, attack - s.enemy_guard)
                row[8:18] = (card.cost / 3, damage / 20, card.block / 12, card.vulnerable / 3,
                              card.weak / 3, card.draw / 3, card.power / 3, card.exhaust,
                              bool(damage and damage >= s.enemy_hp), (card_id + 1) / len(CARDS))
                row[18] = min(card.block, max(0, intent - s.block)) / 12
                if reference >= 0:
                    entities[reference, :11] = (3, *row[8:18])

        if not (s.terminated or s.truncated):
            if s.phase == "combat":
                add(0, Action.END)
                candidates[0, 19] = max(0, intent - s.block) / 20
                for index, card_id in enumerate(s.hand, 1):
                    add(index, Action.CARD, index + 1, card_id)
                    legal[index] = CARDS[card_id].cost <= s.energy
                if s.potions:
                    add(11, Action.POTION, 1)
                    potion_damage = min(s.enemy_hp, max(0, 8 - s.enemy_guard))
                    candidates[11, 9] = potion_damage / 20
                    candidates[11, 16] = potion_damage == s.enemy_hp
                    candidates[11, 20] = s.potions / 3
            elif s.phase == "reward":
                add(0, Action.SKIP)
                for index, card_id in enumerate(s.offers, 1):
                    add(index, Action.REWARD, index + 1, card_id)
            else:
                add(0, Action.REST)
                candidates[0, 21] = min(12, self.max_hp - s.hp) / 12
                add(1, Action.UPGRADE, 2, 9)
                legal[1] = 0 in s.deck
        context = np.array((s.floor / 15, s.turn / 10, s.hp / self.max_hp, s.energy / 3,
                            s.block / 20, s.enemy_hp / 40, intent / 20, len(s.draw) / 20,
                            len(s.discard) / 20, s.relics / 3), np.float32)
        private = np.array(((s.draw[-1] + 1) / len(CARDS) if s.draw else 0, len(s.draw) / 20), np.float32)
        for array in (entities, candidates, legal, context, private):
            array.setflags(write=False)
        self._observation = Observation(entities, candidates, legal, context, private,
                                        macro_mask=s.phase != "combat", step_id=s.step)
        return self._observation

    def _damage(self, amount: int) -> int:
        s = self.state
        guarded = min(amount, s.enemy_guard)
        s.enemy_guard -= guarded
        damage = min(s.enemy_hp, amount - guarded)
        s.enemy_hp -= damage
        return damage

    def _combat_action(self, action: int) -> float:
        s = self.state
        if action == 0:
            lost = min(s.hp, max(0, self._intent() - s.block))
            s.hp -= lost
            s.discard.extend(s.hand)
            s.hand.clear()
            s.weak, s.vulnerable = max(0, s.weak - 1), max(0, s.vulnerable - 1)
            s.turn += 1
            s.block, s.energy = 0, 3
            s.enemy_guard = 3 if s.turn % 3 == 0 else 0
            self._draw_cards(4)
            return -0.04 - 0.035 * lost
        if action == 11:
            s.potions -= 1
            return 0.025 * self._damage(8) - 0.04
        card_id = s.hand.pop(action - 1)
        card = CARDS[card_id]
        s.energy -= card.cost
        damage = 0
        if card.attack:
            attack = card.attack + s.power
            damage = self._damage(attack * 3 // 2 if s.vulnerable else attack)
        useful_block = min(card.block, max(0, self._intent() - s.block))
        s.block += card.block
        s.weak = max(s.weak, card.weak)
        s.vulnerable = max(s.vulnerable, card.vulnerable)
        s.power += card.power
        self._draw_cards(card.draw)
        if not card.exhaust:
            s.discard.append(card_id)
        return 0.025 * damage + 0.008 * useful_block - 0.006

    def step(self, action: int) -> StepResult:
        s, obs = self.state, self.observe()
        if not isinstance(action, (int, np.integer)) or not 0 <= action < len(obs.legal_mask) or not obs.legal_mask[action]:
            raise ValueError(f"Illegal sandbox action: {action}")
        card = None
        if s.phase == "combat" and 1 <= action <= len(s.hand):
            card = CARDS[s.hand[action - 1]].name
        elif s.phase == "reward" and action:
            card = CARDS[s.offers[action - 1]].name
        self._observation = None
        s.step += 1
        reward = 0.0
        if s.phase == "combat":
            reward = self._combat_action(action)
            if s.hp <= 0:
                s.terminated = True
                reward -= 1
            elif s.enemy_hp == 0:
                s.cleared += 1
                reward += 1 + s.hp / self.max_hp * 0.25
                if s.cleared == FLOORS[self.tier]:
                    s.terminated = True
                else:
                    s.phase = "reward"
                    s.offers = self._scenario.sample([2, 3, 4, 5, 6, 7, 8], 3)
                    if s.floor % 5 == 0:
                        s.relics += 1
                        s.potions = min(3, s.potions + 1)
        elif s.phase == "reward":
            if action:
                s.deck.append(s.offers[action - 1])
            if s.floor % 2 == 0 or s.floor % 5 == 0:
                s.phase = "rest"
            else:
                self._advance()
        else:
            if action == 0:
                s.hp = min(self.max_hp, s.hp + 12)
            else:
                s.deck[s.deck.index(0)] = 9
            self._advance()
        s.truncated = s.step >= self.max_steps and not s.terminated
        info: dict[str, InfoValue] = {"win": s.cleared == FLOORS[self.tier], "floor": s.cleared, "hp": s.hp,
                "choice": Action(int(np.argmax(obs.candidates[action, 1:8]))).name.lower()}
        if card is not None:
            info["card"] = card
        return StepResult(self.observe(), reward, s.terminated, s.truncated, info)

    def _advance(self) -> None:
        s = self.state
        s.floor += 1
        if s.floor % 5 == 1:
            s.hp = min(self.max_hp, s.hp + 12)
        self._start_combat()

    def checkpoint(self) -> StateSnapshot:
        return StateSnapshot((self._owner, deepcopy(self.state), self._scenario.getstate(),
                              self._draw_rng.getstate(), self._profile), self.state.step)

    def rewind(self, snapshot: StateSnapshot) -> Observation:
        payload = snapshot.payload
        if not isinstance(payload, tuple) or len(payload) != 5 or payload[0] is not self._owner:
            raise ValueError("Snapshot belongs to another sandbox instance")
        _, state, scenario, draw, profile = payload
        if state.step != snapshot.step_id:
            raise ValueError("Snapshot decision ID mismatch")
        self._state, self._profile = deepcopy(state), profile
        self._scenario.setstate(scenario)
        self._draw_rng.setstate(draw)
        self._observation = None
        return self.observe()

    def reseed(self, hidden_seed: int) -> None:
        self._draw_rng.seed(hidden_seed)
        self._draw_rng.shuffle(self.state.draw)
        self._observation = None

    def _search_key(self, discard: tuple[int, ...]) -> tuple:
        s = self.state
        return (s.enemy_hp, s.enemy_max, s.attack_base, s.enemy_guard, s.energy, s.weak, s.vulnerable, s.power,
                s.potions, s.relics, s.floor, s.cleared, s.turn, s.step, s.phase, tuple(s.deck), tuple(s.hand),
                tuple(s.draw), discard, tuple(s.offers), s.terminated, s.truncated, self._profile,
                self._scenario.getstate(), self._draw_rng.getstate())

    def resource_dominance(self) -> tuple[object, tuple[float, ...]]:
        """Only compare states identical apart from HP and block."""
        s = self.state
        return self._search_key(tuple(s.discard)), (float(s.hp), float(s.block))

    def search_state(self, remaining: int, *, canonical: bool = True
                     ) -> tuple[object | None, tuple[object, tuple[float, ...]]]:
        s = self.state
        # Each action draws at most four cards. Until a shuffle can occur,
        # discard order cannot affect observations or any legal successor.
        discard = sorted(s.discard) if canonical and len(s.draw) >= 4 * remaining else s.discard
        key = self._search_key(tuple(discard))
        resources = (float(s.hp), float(s.block))
        return (self.tier, self.max_steps, key, resources) if canonical else None, (key, resources)

    def export_state(self) -> dict[str, object]:
        """Serialize the live simulation and both random streams using primitives."""
        return {"state": asdict(self.state), "scenario_rng": self._scenario.getstate(),
                "draw_rng": self._draw_rng.getstate(), "profile": self._profile,
                "tier": self.tier, "stratum": self.stratum, "max_steps": self.max_steps}
