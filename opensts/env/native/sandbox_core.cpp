// The feature layout and transitions mirror SandboxBackend's SplitMix64 mode.
#include "sandbox_core.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

namespace {
constexpr int entity_rows = 12, entity_width = 12;
constexpr int candidate_rows = 12, candidate_width = 22;
constexpr int context_width = 10, private_width = 2;
constexpr int max_hp = 34;
constexpr int pile_capacity = 22;  // Eight starter cards and at most 14 rewards.

enum Phase { combat, reward, rest };
enum Action { end, card, potion, take_reward, skip, heal, upgrade };

struct Card {
    int cost, attack, block, vulnerable, weak, draw, power;
    bool exhaust;
};
constexpr Card cards[] = {
    {1, 6, 0, 0, 0, 0, 0, false}, {1, 0, 7, 0, 0, 0, 0, false},
    {1, 4, 0, 2, 0, 0, 0, false}, {1, 0, 4, 0, 2, 0, 0, false},
    {0, 0, 0, 0, 0, 2, 0, true},  {1, 0, 0, 0, 0, 0, 2, true},
    {2, 15, 0, 0, 0, 0, 0, false}, {1, 0, 9, 0, 0, 1, 0, false},
    {0, 4, 0, 0, 0, 0, 0, true},  {1, 9, 0, 0, 0, 0, 0, false},
};

struct Pile {
    std::uint8_t size;
    std::uint8_t items[pile_capacity];

    void push(int id) { items[size++] = static_cast<std::uint8_t>(id); }
    int pop() { return items[--size]; }
    int remove(int at) {
        int id = items[at];
        --size;
        std::memmove(items + at, items + at + 1, size - at);
        return id;
    }
    std::uint8_t* find(int id) { return std::find(items, items + size, id); }
};

struct State {
    std::uint64_t step, scenario_rng, draw_rng;
    int hp, enemy_hp, enemy_max, attack_base, enemy_guard, energy, block;
    int weak, vulnerable, power, potions, relics, floor, cleared, turn, profile;
    Phase phase;
    bool terminated, truncated;
    Pile deck, hand, draw, discard, offers;
};
static_assert(std::is_trivial_v<State> && std::is_standard_layout_v<State> && sizeof(State) <= 2048);

}  // namespace

struct OpenSTSVector {
    std::size_t count;
    int floors, stratum;
    std::uint64_t max_steps;
    State* states;
};

namespace {
using Vector = OpenSTSVector;
using Observations = OpenSTSObservations;
using Outcomes = OpenSTSOutcomes;
constexpr int outcome_width = 7;

std::uint64_t next(std::uint64_t& state) {
    std::uint64_t z = (state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

int below(std::uint64_t& state, std::uint64_t stop) {
    const auto threshold = -stop % stop;
    std::uint64_t value;
    do { value = next(state); } while (value < threshold);
    return static_cast<int>(value % stop);
}

void shuffle(Pile& pile, std::uint64_t& stream) {
    for (int i = pile.size - 1; i > 0; --i) {
        std::swap(pile.items[i], pile.items[below(stream, i + 1)]);
    }
}

void draw_cards(State& s, int count) {
    count = std::min(count, 10 - s.hand.size);
    while (count-- > 0) {
        if (!s.draw.size) {
            if (!s.discard.size) break;
            s.draw = s.discard;
            s.discard.size = 0;
            shuffle(s.draw, s.draw_rng);
        }
        s.hand.push(s.draw.pop());
    }
}

void start_combat(const Vector& vec, State& s) {
    bool boss = vec.floors == 1 ? s.profile == 2 : s.floor % 5 == 0;
    int act = (s.floor - 1) / 5;
    s.enemy_max = 24 + 3 * s.profile + (boss ? 7 : 0) + 3 * act + below(s.scenario_rng, 4);
    s.enemy_hp = s.enemy_max;
    s.attack_base = 9 + s.profile + (boss ? 2 : 0) + act;
    s.energy = 3;
    s.turn = 1;
    s.block = 2 * s.relics;
    s.enemy_guard = s.weak = s.vulnerable = s.power = 0;
    s.hand.size = s.discard.size = 0;
    s.draw = s.deck;
    s.phase = combat;
    shuffle(s.draw, s.draw_rng);
    draw_cards(s, 4);
}

void advance(const Vector& vec, State& s) {
    if (++s.floor % 5 == 1) s.hp = std::min(max_hp, s.hp + 12);
    start_combat(vec, s);
}

int intent(const State& s) {
    int strength = s.attack_base + (s.turn % 3 == 0 ? 3 : 0);
    return s.weak > 0 ? strength * 3 / 4 : strength;
}

int damage(State& s, int amount) {
    int guarded = std::min(amount, s.enemy_guard);
    s.enemy_guard -= guarded;
    int dealt = std::min(s.enemy_hp, amount - guarded);
    s.enemy_hp -= dealt;
    return dealt;
}

bool legal(const State& s, int action) {
    if (!s.floor || s.terminated || s.truncated || action < 0) return false;
    if (action == 0) return true;
    if (s.phase == combat) {
        return action == 11 ? s.potions > 0 : action <= s.hand.size && cards[s.hand.items[action - 1]].cost <= s.energy;
    }
    if (s.phase == reward) return action <= s.offers.size;
    return action == 1 && std::find(s.deck.items, s.deck.items + s.deck.size, 0) != s.deck.items + s.deck.size;
}

void transition(const Vector& vec, State& s, int action, double& result, std::int32_t* info) {
    double gained = 0.0;
    Action choice;
    int id = -1;
    ++s.step;
    if (s.phase == combat) {
        if (action == 0) {
            choice = end;
            int lost = std::min(s.hp, std::max(0, intent(s) - s.block));
            s.hp -= lost;
            for (int i = 0; i < s.hand.size; ++i) s.discard.push(s.hand.items[i]);
            s.hand.size = 0;
            s.weak = std::max(0, s.weak - 1);
            s.vulnerable = std::max(0, s.vulnerable - 1);
            ++s.turn;
            s.block = 0;
            s.energy = 3;
            s.enemy_guard = s.turn % 3 == 0 ? 3 : 0;
            draw_cards(s, 4);
            gained = -0.04 - 0.035 * lost;
        } else if (action == 11) {
            choice = potion;
            --s.potions;
            gained = 0.025 * damage(s, 8) - 0.04;
        } else {
            choice = card;
            id = s.hand.remove(action - 1);
            const Card& c = cards[id];
            s.energy -= c.cost;
            int dealt = 0;
            if (c.attack) {
                int attack = c.attack + s.power;
                dealt = damage(s, s.vulnerable ? attack * 3 / 2 : attack);
            }
            int useful_block = std::min(c.block, std::max(0, intent(s) - s.block));
            s.block += c.block;
            s.weak = std::max(s.weak, c.weak);
            s.vulnerable = std::max(s.vulnerable, c.vulnerable);
            s.power += c.power;
            draw_cards(s, c.draw);
            if (!c.exhaust) s.discard.push(id);
            gained = 0.025 * dealt + 0.008 * useful_block - 0.006;
        }
        if (s.hp <= 0) {
            s.terminated = true;
            gained -= 1;
        } else if (!s.enemy_hp) {
            ++s.cleared;
            gained += 1 + static_cast<double>(s.hp) / max_hp * 0.25;
            if (s.cleared == vec.floors) {
                s.terminated = true;
            } else {
                s.phase = reward;
                int pool[] = {2, 3, 4, 5, 6, 7, 8};
                s.offers.size = 0;
                for (int i = 0; i < 3; ++i) {
                    std::swap(pool[i], pool[i + below(s.scenario_rng, 7 - i)]);
                    s.offers.push(pool[i]);
                }
                if (s.floor % 5 == 0) {
                    ++s.relics;
                    s.potions = std::min(3, s.potions + 1);
                }
            }
        }
    } else if (s.phase == reward) {
        choice = action ? take_reward : skip;
        if (action) {
            id = s.offers.items[action - 1];
            s.deck.push(id);
        }
        if (s.floor % 2 == 0 || s.floor % 5 == 0) s.phase = rest;
        else advance(vec, s);
    } else {
        choice = action ? upgrade : heal;
        if (action) *s.deck.find(0) = 9;
        else s.hp = std::min(max_hp, s.hp + 12);
        advance(vec, s);
    }
    s.truncated = s.step >= vec.max_steps && !s.terminated;
    result = gained;
    const std::int32_t values[] = {s.terminated, s.truncated, s.cleared == vec.floors, s.cleared, s.hp, choice, id};
    std::memcpy(info, values, sizeof(values));
}

void observe(const State& s, const Observations& out, std::size_t i) {
    float* entities = out.entities + i * entity_rows * entity_width;
    float* candidates = out.candidates + i * candidate_rows * candidate_width;
    auto* mask = out.legal + i * candidate_rows;
    std::fill_n(entities, entity_rows * entity_width, 0.0f);
    std::fill_n(candidates, candidate_rows * candidate_width, 0.0f);
    std::fill_n(mask, candidate_rows, 0);
    const int incoming = intent(s);
    const int unblocked = std::max(0, incoming - s.block);
    const float player[] = {1, s.hp / 34.0f, s.energy / 3.0f, s.block / 20.0f,
                            s.power / 10.0f, s.potions / 3.0f, s.relics / 3.0f};
    const float enemy[] = {2, s.enemy_hp / static_cast<float>(std::max(1, s.enemy_max)), incoming / 20.0f,
                           s.weak / 3.0f, s.vulnerable / 3.0f, s.enemy_guard / 10.0f, s.enemy_hp / 40.0f};
    std::copy_n(player, 7, entities);
    std::copy_n(enemy, 7, entities + entity_width);
    auto add = [&](int index, Action action, int reference = -1, int id = -1) {
        float* row = candidates + index * candidate_width;
        row[0] = static_cast<float>(reference);
        row[1 + action] = 1;
        mask[index] = 1;
        if (id >= 0) {
            const Card& c = cards[id];
            int attack = c.attack ? c.attack + s.power : 0;
            if (s.vulnerable) attack = attack * 3 / 2;
            int preview = std::max(0, attack - s.enemy_guard);
            const float features[] = {c.cost / 3.0f, preview / 20.0f, c.block / 12.0f, c.vulnerable / 3.0f,
                                      c.weak / 3.0f, c.draw / 3.0f, c.power / 3.0f, static_cast<float>(c.exhaust),
                                      static_cast<float>(preview && preview >= s.enemy_hp), (id + 1) / 10.0f};
            std::copy_n(features, 10, row + 8);
            row[18] = std::min(c.block, unblocked) / 12.0f;
            if (reference >= 0) {
                float* entity = entities + reference * entity_width;
                entity[0] = 3;
                std::copy_n(features, 10, entity + 1);
            }
        }
        return row;
    };
    if (!s.terminated && !s.truncated) {
        if (s.phase == combat) {
            add(0, end)[19] = unblocked / 20.0f;
            for (int j = 1; j <= s.hand.size; ++j) {
                int id = s.hand.items[j - 1];
                add(j, card, j + 1, id);
                mask[j] = cards[id].cost <= s.energy;
            }
            if (s.potions) {
                float* row = add(11, potion, 1);
                int preview = std::min(s.enemy_hp, std::max(0, 8 - s.enemy_guard));
                row[9] = preview / 20.0f;
                row[16] = preview == s.enemy_hp;
                row[20] = s.potions / 3.0f;
            }
        } else if (s.phase == reward) {
            add(0, skip);
            for (int j = 1; j <= s.offers.size; ++j) add(j, take_reward, j + 1, s.offers.items[j - 1]);
        } else {
            add(0, heal)[21] = std::min(12, max_hp - s.hp) / 12.0f;
            add(1, upgrade, 2, 9);
            mask[1] = legal(s, 1);
        }
    }
    const float context[] = {s.floor / 15.0f, s.turn / 10.0f, player[1], player[2], player[3], enemy[6], enemy[2],
                             s.draw.size / 20.0f, s.discard.size / 20.0f, player[6]};
    std::copy_n(context, context_width, out.context + i * context_width);
    out.private_features[i * private_width] = s.draw.size ? (s.draw.items[s.draw.size - 1] + 1) / 10.0f : 0;
    out.private_features[i * private_width + 1] = context[7];
    out.macro[i] = s.phase != combat;
    out.steps[i] = s.step;
}
}  // namespace

extern "C" {
Vector* opensts_vec_create(std::size_t count, int floors, int stratum, std::uint64_t max_steps) {
    if (!count || (floors != 1 && floors != 5 && floors != 15) || stratum < -1 || stratum > 2 || !max_steps
        || count > SIZE_MAX / sizeof(State)) return nullptr;
    auto* vec = new (std::nothrow) Vector{count, floors, stratum, max_steps, nullptr};
    if (vec) {
        vec->states = new (std::nothrow) State[count]{};
        if (!vec->states) { delete vec; return nullptr; }
    }
    return vec;
}

void opensts_vec_destroy(Vector* vec) {
    if (!vec) return;
    delete[] vec->states;
    delete vec;
}

void opensts_vec_reset(Vector* vec, std::size_t first, std::size_t count, const std::uint64_t* seeds,
                       const Observations* out) {
    for (std::size_t j = 0; j < count; ++j) {
        std::size_t i = first + j;
        State& s = vec->states[i];
        std::memset(&s, 0, sizeof(s));
        s.hp = max_hp;
        s.potions = s.floor = 1;
        s.scenario_rng = seeds[j];
        s.draw_rng = seeds[j] ^ UINT64_C(0x5A9E2D);
        s.profile = vec->stratum < 0 ? below(s.scenario_rng, 3) : vec->stratum;
        for (int id : {0, 0, 0, 1, 1, 2, 3, 4}) s.deck.push(id);
        start_combat(*vec, s);
        observe(s, *out, i);
    }
}

// Validate the complete batch before mutating any row. Return the first invalid row plus one.
std::size_t opensts_vec_step(Vector* vec, std::size_t count, const std::int32_t* actions,
                             const Observations* out, const Outcomes* results) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!legal(vec->states[i], actions[i])) return i + 1;
    }
    for (std::size_t i = 0; i < count; ++i) {
        transition(*vec, vec->states[i], actions[i], results->rewards[i], results->info + i * outcome_width);
        observe(vec->states[i], *out, i);
    }
    return 0;
}

void opensts_vec_observe(const Vector* vec, std::size_t i, const Observations* out) { observe(vec->states[i], *out, i); }
std::size_t opensts_snapshot_size() { return sizeof(State); }
void opensts_checkpoint(const Vector* vec, std::size_t i, void* snapshot) { std::memcpy(snapshot, &vec->states[i], sizeof(State)); }
void opensts_rewind(Vector* vec, std::size_t i, const void* snapshot) { std::memcpy(&vec->states[i], snapshot, sizeof(State)); }
// Internal search key: ignore inactive pile bytes and separate the monotone resources.
void opensts_search_key(const Vector* vec, std::size_t i, std::uint64_t remaining, void* key,
                        std::int32_t* resources) {
    State state;
    std::memcpy(&state, &vec->states[i], sizeof(State));
    resources[0] = state.hp;
    resources[1] = state.block;
    state.hp = state.block = 0;
    if (remaining <= static_cast<std::uint64_t>(state.draw.size / 4)) {
        std::sort(state.discard.items, state.discard.items + state.discard.size);
    }
    for (auto* pile : {&state.deck, &state.hand, &state.draw, &state.discard, &state.offers}) {
        std::fill(pile->items + pile->size, pile->items + pile_capacity, 0);
    }
    std::memcpy(key, &state, sizeof(State));
}

void opensts_reseed(Vector* vec, std::size_t i, std::uint64_t seed) {
    auto& s = vec->states[i];
    s.draw_rng = seed;
    shuffle(s.draw, s.draw_rng);
}
}
