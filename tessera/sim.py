"""One world: the Big Bang, then step after step. Deterministic for a given seed and inputs.

A step: sense -> think -> eat and drink -> attack -> give -> call and mark -> move -> pay the costs of living and
learn from how it went -> mate -> die -> plants grow, meat rots, scent fades.
"""
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from tessera import nature
from tessera.config import (
    DEEP,
    MOVES,
    N_OUTPUTS,
    OUT_ATTACK,
    OUT_EAT,
    OUT_GIVE,
    OUT_MARK,
    OUT_MATE,
    OUT_VOICE,
    SHALLOW,
    STEPS_PER_HOUR,
    Params,
    paced,
)
from tessera.creatures import Floats, Genome, Population, child_of, digestion, random_genome
from tessera.diversity import kin_nearby, kinship, line_count, species_count
from tessera.senses import sense
from tessera.world import Ground, clock

MOVE_DX = np.array([dx for dx, _ in MOVES], np.int64)
MOVE_DY = np.array([dy for _, dy in MOVES], np.int64)


@dataclass(frozen=True)
class Event:
    step: int
    kind: str  # "birth" | "death" | "nature"
    ident: int
    other: int  # birth: mother id; death: age in steps
    detail: str  # birth: "father <id>"; death: "starved" | "thirst" | "old age" | "illness" | "fire" |
    # "killed by <id>"; nature: what happened ("drought begins (3.2 days)", "outbreak over", ...)


@dataclass
class Tally:
    """Counters between two census lines."""
    steps: int = 0
    creature_steps: int = 0
    on_food: int = 0
    ate_on_food: int = 0
    off_food: int = 0
    ate_off_food: int = 0
    moved: int = 0
    births: int = 0
    starved: int = 0
    thirst: int = 0
    killed: int = 0
    old_age: int = 0
    illness: int = 0
    burned: int = 0
    copied: int = 0  # steps on which a creature copied a neighbour
    attacks: int = 0
    gifts: int = 0
    marks: int = 0
    drinks: int = 0
    attack_kin: float = 0.0  # summed kinship between attacker and victim, so the mean says who gets bitten
    gift_kin: float = 0.0


def _odds(logits: Floats) -> Floats:
    out: Floats = 1 / (1 + np.exp(-logits))
    return out


def _chance(rng: np.random.Generator, logits: Floats) -> NDArray[np.bool_]:
    """Noisy nervous systems: an output is a leaning, carried out with the probability it gives."""
    out: NDArray[np.bool_] = rng.random(len(logits)) < _odds(logits)
    return out


@dataclass
class Sim:
    params: Params
    seed: int
    founders: list[Genome] | None
    rng: np.random.Generator = field(init=False)
    ground: Ground = field(init=False)
    pop: Population = field(init=False)
    step_no: int = 0
    next_id: int = 1
    events: list[Event] = field(default_factory=list)
    census: list[dict[str, float]] = field(default_factory=list)
    tally: Tally = field(default_factory=Tally)
    parents: dict[int, int] = field(default_factory=dict)  # child -> mother, for family lines

    def __post_init__(self) -> None:
        self.params = paced(self.params)
        self.rng = np.random.default_rng(self.seed)
        self.ground = Ground(self.rng, self.params)
        self.pop = Population(self.params)
        self._big_bang()

    def _big_bang(self) -> None:
        genomes = self.founders or [random_genome(self.rng, self.params) for _ in range(self.params.founders)]
        land = np.flatnonzero(self.ground.terrain.ravel() != DEEP)
        cells = self.rng.choice(land, size=len(genomes), replace=False)
        for genome, cell in zip(genomes, cells, strict=True):
            ident = self._new_id()
            y, x = divmod(int(cell), self.params.size)
            self.pop.add(genome, ident, founder=ident, parents=(0, 0), generation=0, born=0, x=x, y=y,
                         energy=self.params.founder_energy)

    def _new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def alive(self) -> int:
        return self.pop.n

    def _occupancy(self) -> NDArray[np.int64]:
        occ = np.full((self.params.size, self.params.size), -1, np.int64)
        n = self.pop.n
        occ[self.pop.y[:n], self.pop.x[:n]] = np.arange(n)
        return occ

    def _facing(self, occ: NDArray[np.int64]) -> NDArray[np.int64]:
        """Row of the creature each one faces, or -1."""
        n, pop = self.pop.n, self.pop
        fx = pop.x[:n] + MOVE_DX[pop.heading[:n]]
        fy = pop.y[:n] + MOVE_DY[pop.heading[:n]]
        inside = (fx >= 0) & (fx < self.params.size) & (fy >= 0) & (fy < self.params.size)
        out = np.full(n, -1, np.int64)
        out[inside] = occ[fy[inside], fx[inside]]
        return out

    def step(self) -> None:
        p, pop, ground, t = self.params, self.pop, self.ground, self.tally
        if p.synthetic_weather and self.step_no % STEPS_PER_HOUR == 0:
            ground.weather_tick(self.rng)
        if self.step_no % STEPS_PER_HOUR == 0:
            self._nature(nature.hourly(ground, pop, p, self.rng, clock(p, self.step_no)))
        n = pop.n
        occ = self._occupancy()
        near = nature.neighbour_rows(occ, pop.x[:n], pop.y[:n])
        senses = sense(p, pop, ground, occ, self.step_no)

        # Think. Only switched-on neurons fire; the rest stay at zero.
        switched_on = np.arange(p.hidden)[None, :] < pop.brain_size[:n, None]
        inputs = np.concatenate([senses, pop.hidden[:n]], axis=1)
        hidden = np.tanh(np.einsum("ni,nih->nh", inputs, pop.w1_gene[:n])) * switched_on
        with_bias = np.concatenate([hidden, np.ones((n, 1))], axis=1)
        out = np.einsum("nh,nho->no", with_bias, pop.w2[:n])
        pop.hidden[:n] = hidden

        # Outputs are leanings: a move is drawn from the five move scores; the rest happen with their probability.
        scores = np.exp(out[:, :5] - out[:, :5].max(axis=1, keepdims=True))
        move_odds = scores / scores.sum(axis=1, keepdims=True)
        cumulative = np.cumsum(move_odds, axis=1)
        move = np.minimum((cumulative < self.rng.random((n, 1))).sum(axis=1), 4)
        eat = _chance(self.rng, out[:, OUT_EAT])
        mate = _chance(self.rng, out[:, OUT_MATE])
        rested = pop.rested_at[:n] <= self.step_no
        attack = rested & _chance(self.rng, out[:, OUT_ATTACK] - p.attack_threshold)
        give = ~attack & _chance(self.rng, out[:, OUT_GIVE] - p.give_threshold)
        mark = _chance(self.rng, out[:, OUT_MARK] - p.mark_threshold)
        pop.voice[:n] = np.tanh(out[:, OUT_VOICE])
        pop.heading[:n] = np.where(move > 0, move, pop.heading[:n])
        # Remember what was done against what was likely (trial and error: a surprise later makes it more or
        # less likely next time).
        did = np.zeros((n, N_OUTPUTS))
        did[np.arange(n), move] = 1.0
        did[:, :5] -= move_odds
        did[:, OUT_EAT] = eat - _odds(out[:, OUT_EAT])
        did[:, OUT_MATE] = mate - _odds(out[:, OUT_MATE])
        did[:, OUT_GIVE] = np.where(attack, 0.0, give - _odds(out[:, OUT_GIVE] - p.give_threshold))
        did[:, OUT_MARK] = mark - _odds(out[:, OUT_MARK] - p.mark_threshold)
        if not p.bite_from_hunger:
            did[:, OUT_ATTACK] = np.where(rested, attack - _odds(out[:, OUT_ATTACK] - p.attack_threshold), 0.0)
        pop.trace[:n] = p.trace_decay * pop.trace[:n] + with_bias[:, :, None] * did[:, None, :]
        facing = self._facing(occ)
        if p.bite_from_hunger:
            attack = rested & eat & (ground.food[pop.y[:n], pop.x[:n]] < p.bite) & (facing >= 0)
        before = pop.energy[:n].copy()
        x, y = pop.x[:n], pop.y[:n]
        growing = np.minimum(1.0, p.juvenile_floor + (1 - p.juvenile_floor) * pop.age[:n] / p.juvenile_age)
        plant_eff, meat_eff = digestion(pop.diet[:n])

        # Eat and drink.
        here = ground.food[y, x]
        plant_bite = np.where(eat, np.minimum(here, p.bite), 0.0)
        meat_bite = np.where(eat, np.minimum(ground.meat[y, x], p.bite), 0.0)
        ground.food[y, x] -= plant_bite
        ground.meat[y, x] -= meat_bite
        gain = (plant_bite * plant_eff + meat_bite * meat_eff) * growing
        pop.energy[:n] = np.minimum(pop.energy[:n] + gain, p.energy_max) - eat * p.eat_cost
        drinking = eat & ground.drinkable_now()[y, x]
        # Grazing a nearly bare cell wears the soil out; it recovers slowly when left alone.
        worn = np.flatnonzero(eat & (here < 0.05) & (ground.cap[y, x] > 0))
        np.subtract.at(ground.fertility, (y[worn], x[worn]), p.exhaust_per_bite)
        np.maximum(ground.fertility, p.fertility_floor, out=ground.fertility)
        pop.water[:n] = np.minimum(1.0, pop.water[:n] + drinking * p.drink)

        # Attack and give go to whoever stands in the direction a creature faces.
        hits = np.flatnonzero(attack & (facing >= 0))
        last_attacker = np.full(n, -1, np.int64)
        if len(hits):
            victims = facing[hits]
            np.subtract.at(pop.energy, victims, p.attack_damage)
            pop.energy[hits] += p.attack_damage * p.attack_yield * meat_eff[hits] * growing[hits] - p.attack_cost
            last_attacker[victims] = pop.ident[hits]
        gifts = np.flatnonzero(give & (facing >= 0) & (pop.energy[:n] > p.give_amount + 0.1))
        if len(gifts):
            pop.energy[gifts] -= p.give_amount
            np.add.at(pop.energy, facing[gifts], p.give_amount)
        pop.rested_at[hits] = self.step_no + p.attack_rest
        np.minimum(pop.energy[:n], p.energy_max, out=pop.energy[:n])
        marks = np.flatnonzero(mark)
        np.add.at(ground.scent, (y[marks], x[marks]), 1.0)
        pop.energy[marks] -= p.mark_cost

        # Move.
        tx = np.clip(x + MOVE_DX[move], 0, p.size - 1)
        ty = np.clip(y + MOVE_DY[move], 0, p.size - 1)
        inside = (x + MOVE_DX[move] == tx) & (y + MOVE_DY[move] == ty)
        wants = (move != 0) & inside & (ground.terrain[ty, tx] != DEEP) & (occ[ty, tx] < 0)
        order = self.rng.permutation(n)
        movers = order[wants[order]]
        _, first = np.unique(ty[movers] * p.size + tx[movers], return_index=True)
        winners = movers[first]
        wy, wx = ty[winners], tx[winners]
        ground_kind = np.where(ground.flooded[wy, wx], SHALLOW, ground.terrain[wy, wx])  # flood water slows you
        pop.energy[winners] -= p.move_base_cost + np.asarray(p.move_cost)[ground_kind]
        moved_to = np.zeros(n, np.int64)
        moved_to[winners] = move[winners]
        pop.x[winners], pop.y[winners] = tx[winners], ty[winners]

        # The costs of living: body, brain, and cold (less with company or rock alongside).
        rocky = np.pad(ground.rocky, 1)
        beside_rock = sum(rocky[pop.y[:n] + 1 + dy, pop.x[:n] + 1 + dx] for dx, dy in MOVES[1:])
        shelter = 1 + p.shelter_per_neighbour * (senses[:, 15:19].sum(axis=1) + beside_rock)
        living = p.metabolism + p.brain_cost * pop.brain_size[:n]
        cold = p.cold_cost * nature.felt_cold(ground, p, clock(p, self.step_no)) / shelter
        pop.energy[:n] -= living + cold
        in_fire = ground.fire[pop.y[:n], pop.x[:n]] > 0
        pop.energy[:n] -= p.sick_cost * (pop.sick_left[:n] > 0) + p.fire_damage * in_fire
        pop.water[:n] -= p.thirst

        # Learn from how it went: energy above the cost of just living is "good".
        change = pop.energy[:n] - before
        # Learning follows surprise (better or worse than usual) and credits recent decisions; what was learned
        # slowly fades back toward the inborn brain. How fast it learns (|eta|) is a gene.
        reward = np.tanh((change + living + cold) * p.reward_gain)
        surprise = reward - pop.expected[:n]
        pop.expected[:n] += p.expect_rate * surprise
        learned = pop.w2[:n] + (np.abs(pop.eta[:n]) * surprise)[:, None, None] * pop.trace[:n]
        # Copying: watch the neighbour doing best (its energy rose most last step) and lean toward what it did.
        their_delta = np.where(near >= 0, pop.delta[np.maximum(near, 0)], -np.inf)
        best = np.argmax(their_delta, axis=1)
        model = near[np.arange(n), best]
        success = np.where(model >= 0, np.tanh(np.maximum(their_delta[np.arange(n), best], 0.0) * p.reward_gain), 0.0)
        model = np.maximum(model, 0)
        seen = np.zeros((n, N_OUTPUTS))
        seen[np.arange(n), pop.last_move[model]] = 1.0
        seen[:, :5] -= move_odds
        seen[:, OUT_EAT] = pop.last_ate[model] - _odds(out[:, OUT_EAT])
        learned += (np.abs(pop.copying[:n]) * success)[:, None, None] * with_bias[:, :, None] * seen[:, None, :]
        t.copied += int((success > 0).sum())
        learned -= p.forget_rate * (learned - pop.w2_gene[:n])
        pop.w2[:n] = np.clip(learned, -p.weight_limit, p.weight_limit)
        pop.delta[:n] = change
        pop.age[:n] += 1
        pop.last_move[:n], pop.last_ate[:n] = moved_to, eat
        pop.last_bit[:n] = 0.0
        pop.last_bit[hits] = 1.0

        on_food, off_food = here > 0.1, here < 0.02
        t.steps += 1
        t.creature_steps += n
        t.on_food += int(on_food.sum())
        t.ate_on_food += int((on_food & eat).sum())
        t.off_food += int(off_food.sum())
        t.ate_off_food += int((off_food & eat).sum())
        t.moved += len(winners)
        t.attacks += len(hits)
        t.gifts += len(gifts)
        if len(hits) or len(gifts):
            genes = pop.genes()
            t.attack_kin += float(kinship(genes[hits], genes[facing[hits]]).sum())
            t.gift_kin += float(kinship(genes[gifts], genes[facing[gifts]]).sum())
        t.marks += len(marks)
        t.drinks += int(drinking.sum())

        self._nature(nature.step(ground, pop, p, self.rng, self._occupancy(), self.step_no))
        if p.allow_reproduction:
            self._births(mate)
        self._deaths(last_attacker)
        ground.grow(p, self.step_no, self._occupancy() >= 0)
        ground.decay(p)
        self.step_no += 1
        if self.step_no % STEPS_PER_HOUR == 0:
            self._census()

    def _births(self, mate: NDArray[np.bool_]) -> None:
        """Two neighbours who both want young, both grown, fed and watered: a child appears beside them."""
        p, pop = self.params, self.pop
        n = len(mate)
        ready = mate & (pop.age[:n] >= p.mature_age) & (pop.energy[:n] >= p.repro_energy) & (pop.water[:n] > 0.3)
        if ready.sum() < 2:
            return
        occ = self._occupancy()
        paired = np.zeros(n, bool)
        for row in self.rng.permutation(np.flatnonzero(ready)):
            if paired[row]:
                continue
            partner = -1
            for k in self.rng.permutation(4) + 1:
                cx, cy = int(pop.x[row] + MOVE_DX[k]), int(pop.y[row] + MOVE_DY[k])
                if 0 <= cx < p.size and 0 <= cy < p.size:
                    other = int(occ[cy, cx])
                    if other >= 0 and other < n and ready[other] and not paired[other]:
                        partner = other
                        break
            if partner < 0:
                continue
            spot = self._free_spot_beside(occ, (int(row), partner))
            if spot is None:
                continue
            cx, cy = spot
            ident = self._new_id()
            mother, father = int(row), partner
            child = pop.add(child_of(self.rng, p, pop.genome(mother), pop.genome(father)), ident,
                            int(pop.founder[mother]), (int(pop.ident[mother]), int(pop.ident[father])),
                            max(int(pop.generation[mother]), int(pop.generation[father])) + 1, self.step_no, cx, cy,
                            p.child_energy)
            occ[cy, cx] = child
            paired[mother] = paired[father] = True
            pop.energy[mother] -= p.repro_cost
            pop.energy[father] -= p.repro_cost
            self.events.append(Event(self.step_no, "birth", ident, int(pop.ident[mother]),
                                     f"father {int(pop.ident[father])}"))
            self.parents[ident] = int(pop.ident[mother])
            self.tally.births += 1

    def _nature(self, lines: list[str]) -> None:
        for line in lines:
            self.events.append(Event(self.step_no, "nature", 0, 0, line))

    def _free_spot_beside(self, occ: NDArray[np.int64], rows: tuple[int, int]) -> tuple[int, int] | None:
        p, pop = self.params, self.pop
        for row in rows:
            for k in self.rng.permutation(4) + 1:
                cx, cy = int(pop.x[row] + MOVE_DX[k]), int(pop.y[row] + MOVE_DY[k])
                if 0 <= cx < p.size and 0 <= cy < p.size and self.ground.terrain[cy, cx] != DEEP and occ[cy, cx] < 0:
                    return cx, cy
        return None

    def _deaths(self, last_attacker: NDArray[np.int64]) -> None:
        p, pop, n = self.params, self.pop, self.pop.n
        attacked = np.full(n, -1, np.int64)
        attacked[: len(last_attacker)] = last_attacker
        starved = pop.energy[:n] <= 0
        dry = ~starved & (pop.water[:n] <= 0)
        old = ~starved & ~dry & (pop.age[:n] >= pop.max_age[:n])
        dead = starved | dry | old
        if not dead.any():
            return
        killed = ill = burned = 0
        for row in np.flatnonzero(dead):
            self.ground.meat[pop.y[row], pop.x[row]] += p.carcass_meat + max(0.0, float(pop.energy[row]))
            if starved[row] and attacked[row] >= 0:
                cause = f"killed by {int(attacked[row])}"
                killed += 1
            elif starved[row] and self.ground.fire[pop.y[row], pop.x[row]] > 0:
                cause = "fire"
                burned += 1
            elif starved[row] and pop.sick_left[row] > 0:
                cause = "illness"
                ill += 1
            else:
                cause = "starved" if starved[row] else "thirst" if dry[row] else "old age"
            self.events.append(Event(self.step_no, "death", int(pop.ident[row]), int(pop.age[row]), cause))
        self.tally.killed += killed
        self.tally.illness += ill
        self.tally.burned += burned
        self.tally.starved += int(starved.sum()) - killed - ill - burned
        self.tally.thirst += int(dry.sum())
        self.tally.old_age += int(old.sum())
        pop.keep(~dead)

    def _census(self) -> None:
        t, pop, n = self.tally, self.pop, self.pop.n
        steps = max(1, t.creature_steps)
        near, everyone = kin_nearby(pop.genes(), pop.x[:n], pop.y[:n])
        self.census.append({
            "hour": self.step_no / STEPS_PER_HOUR,
            "alive": n,
            "families": len(np.unique(pop.founder[:n])),
            "lines": line_count([int(i) for i in pop.ident[:n]], self.parents),
            "species": species_count(pop.genes()),
            "oldest_h": float(pop.age[:n].max()) / STEPS_PER_HOUR if n else 0.0,
            "max_generation": int(pop.generation[:n].max()) if n else 0,
            "mean_energy": float(pop.energy[:n].mean()) if n else 0.0,
            "mean_water": float(pop.water[:n].mean()) if n else 0.0,
            "mean_brain": float(pop.brain_size[:n].mean()) if n else 0.0,
            "mean_diet": float(pop.diet[:n].mean()) if n else 0.0,
            "hunters": int((pop.diet[:n] > 0.5).sum()),
            "voice_spread": float(pop.voice[:n].std()) if n else 0.0,
            "food": float(self.ground.food.sum()),
            "eat_on_food": t.ate_on_food / max(1, t.on_food),
            "eat_off_food": t.ate_off_food / max(1, t.off_food),
            "move_rate": t.moved / steps,
            "attack_rate": t.attacks / steps,
            "gift_rate": t.gifts / steps,
            "attack_kin": t.attack_kin / t.attacks if t.attacks else float("nan"),
            "gift_kin": t.gift_kin / t.gifts if t.gifts else float("nan"),
            "kin_near": near,
            "kin_all": everyone,
            "mark_rate": t.marks / steps,
            "births": t.births,
            "starved": t.starved,
            "thirst": t.thirst,
            "killed": t.killed,
            "old_age": t.old_age,
            "raining": float(self.ground.raining),
            "illness": t.illness,
            "burned": t.burned,
            "copy_rate": t.copied / steps,
            "mean_copying": float(np.abs(pop.copying[:n]).mean()) if n else 0.0,
            "mean_learning": float(np.abs(pop.eta[:n]).mean()) if n else 0.0,
            "sick": int((pop.sick_left[:n] > 0).sum()),
            "immune": int(pop.immune[:n].sum()),
            "fertility": float(self.ground.fertility[self.ground.cap > 0].mean()),
            "drought": float(self.ground.drought_left > 0),
            "cold_snap": float(self.ground.cold_snap_left > 0),
            "flood": float(self.ground.flood_left > 0),
            "burning": int((self.ground.fire > 0).sum()),
        })
        self.tally = Tally()

    def run(self, steps: int) -> None:
        for _ in range(steps):
            if self.pop.n == 0:
                return
            self.step()
