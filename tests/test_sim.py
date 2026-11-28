import hashlib
from dataclasses import replace
from datetime import datetime

import numpy as np

from tessera.config import DEEP, MEADOW, OUT_ATTACK, OUT_EAT, Params, paced
from tessera.creatures import random_genome
from tessera.senses import sense
from tessera.sim import Sim


def small() -> Params:
    return Params(size=16, founders=40, start=datetime(2026, 11, 21, 12, 0))


def fingerprint(sim: Sim) -> str:
    n = sim.pop.n
    h = hashlib.sha256()
    for column in (sim.pop.ident[:n], sim.pop.x[:n], sim.pop.y[:n], sim.pop.energy[:n], sim.pop.w2[:n],
                   sim.ground.food):
        h.update(np.ascontiguousarray(column).tobytes())
    return h.hexdigest()


def test_same_seed_same_world() -> None:
    a, b = Sim(small(), 7, None), Sim(small(), 7, None)
    a.run(3000)
    b.run(3000)
    assert fingerprint(a) == fingerprint(b)


def test_different_seed_different_world() -> None:
    a, b = Sim(small(), 7, None), Sim(small(), 8, None)
    assert not np.array_equal(a.ground.terrain, b.ground.terrain)


def test_one_creature_per_cell_and_never_in_deep_water() -> None:
    sim = Sim(small(), 3, None)
    for _ in range(2000):
        sim.step()
        n = sim.pop.n
        cells = sim.pop.y[:n] * 16 + sim.pop.x[:n]
        assert len(np.unique(cells)) == n
        assert not (sim.ground.terrain[sim.pop.y[:n], sim.pop.x[:n]] == DEEP).any()


def test_nobody_is_ever_added_after_the_big_bang_except_by_birth() -> None:
    sim = Sim(small(), 5, None)
    sim.run(20_000)
    births = sum(1 for e in sim.events if e.kind == "birth")
    deaths = sum(1 for e in sim.events if e.kind == "death")
    assert sim.alive() == 40 + births - deaths


def test_a_dead_world_stays_dead() -> None:
    params = small()
    sim = Sim(params, 1, None)
    sim.pop.keep(np.zeros(sim.pop.n, bool))
    sim.run(1000)
    assert sim.alive() == 0
    assert sim.step_no == 0


def test_starving_creature_dies_and_leaves_meat() -> None:
    params = small()
    still = random_genome(np.random.default_rng(0), params)
    still.w2[:] = 0.0
    still.w2[-1] = [20.0] + [-20.0] * 10  # bias row: always stay, never do anything else
    sim = Sim(params, 2, [still])
    sim.pop.energy[0] = 1e-6
    x, y = int(sim.pop.x[0]), int(sim.pop.y[0])
    sim.ground.food[y, x] = 0.0
    sim.step()
    assert sim.alive() == 0
    assert sim.events[-1].detail == "starved"
    assert sim.ground.meat[y, x] > 0.49  # a carcass, already rotting a little


def test_after_an_attack_a_creature_must_rest_before_the_next() -> None:
    params = replace(small(), bite_from_hunger=False)
    rng = np.random.default_rng(0)
    fighter, target = random_genome(rng, params), random_genome(rng, params)
    for genome in (fighter, target):
        genome.w2[:] = 0.0
        genome.w2[-1] = [4.0] + [-4.0] * 10  # always stay, never do anything else (weights are capped at +-4)
        genome.eta, genome.copying = 0.0, 0.0  # and never learn or copy its way out of it
    fighter.w2[-1, OUT_ATTACK] = 4.0  # ...except attack: half the time once rested (urge 4 - threshold 4)
    sim = Sim(params, 3, [fighter, target])
    sim.ground.terrain[4:7, 4:8] = DEEP  # a two-cell island: neither can wander off
    sim.ground.terrain[5, 5:7] = MEADOW
    sim.pop.x[:2], sim.pop.y[:2] = (5, 6), (5, 5)  # side by side
    for _ in range(2 * params.attack_rest):
        sim.pop.heading[0] = 2  # the fighter keeps facing east, at the target
        sim.step()
    assert sim.tally.attacks == 2


def test_species_split_only_when_genomes_drift_apart() -> None:
    from tessera.diversity import species_count

    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 50)
    kin = np.stack([base + rng.normal(0, 0.1, 50) for _ in range(10)])
    other = np.stack([base + 5 + rng.normal(0, 0.1, 50) for _ in range(10)])
    assert species_count(kin) == 1
    assert species_count(np.concatenate([kin, other])) == 2


def test_lines_group_by_great_great_grandparent() -> None:
    from tessera.diversity import line_count

    parents = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 4}  # four steps up: 6 reaches 2, 7 reaches 1
    assert line_count([6], parents) == 1
    assert line_count([6, 7], parents) == 2


def test_nothing_grows_under_a_creature_but_piles_still_rot() -> None:
    from tessera.config import MEADOW
    from tessera.world import Ground

    params = small()
    ground = Ground(np.random.default_rng(0), params)
    meadow = np.argwhere(ground.terrain == MEADOW)
    (y1, x1), (y2, x2) = meadow[0], meadow[1]
    ground.food[y1, x1] = 0.0
    ground.food[y2, x2] = 5.0
    trodden = np.zeros_like(ground.food, bool)
    trodden[y1, x1] = trodden[y2, x2] = True
    ground.grow(params, 0, trodden)
    assert ground.food[y1, x1] == 0.0
    assert ground.food[y2, x2] < 5.0


def test_bushes_sit_on_good_ground_and_are_richer() -> None:
    from tessera.config import MEADOW, SCRUB
    from tessera.world import Ground

    ground = Ground(np.random.default_rng(4), small())
    assert ground.bushes.any()
    assert np.isin(ground.terrain[ground.bushes], (MEADOW, SCRUB)).all()
    assert (ground.cap[ground.bushes] > ground.cap[~ground.bushes].max()).all()


def test_smell_points_toward_food_a_few_cells_away() -> None:
    params = small()
    sniffer = random_genome(np.random.default_rng(0), params)
    sim = Sim(params, 2, [sniffer])
    sim.ground.food[:] = 0.0
    x, y = int(sim.pop.x[0]), int(sim.pop.y[0])
    east = min(x + 3, 15)
    sim.ground.food[y, east] = 3.0
    smell = sense(params, sim.pop, sim.ground, sim._occupancy(), 0)[0, 31:35]  # plant smell N, E, S, W
    if east > x + 1:
        assert smell[1] > 0 and smell[0] == smell[2] == smell[3] == 0


def test_kin_nearby_is_higher_when_families_live_together() -> None:
    from tessera.diversity import kin_nearby
    rng = np.random.default_rng(0)
    family_a, family_b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    genes = np.array([family_a + rng.normal(0, 0.1, 500) for _ in range(3)]
                     + [family_b + rng.normal(0, 0.1, 500) for _ in range(3)])
    x = np.array([0, 1, 0, 20, 21, 20])  # each family in its own corner
    y = np.array([0, 0, 1, 20, 20, 21])
    near, everyone = kin_nearby(genes, x, y)
    assert near > 0.9 and everyone < 0.5


def test_with_bite_from_hunger_eating_on_bare_ground_bites_the_neighbour() -> None:
    params = replace(small(), bite_from_hunger=True)
    rng = np.random.default_rng(0)
    eater, other = random_genome(rng, params), random_genome(rng, params)
    for genome in (eater, other):
        genome.w2[:] = 0.0
        genome.w2[-1] = [4.0] + [-4.0] * 10  # always stay, never do anything else (weights are capped at +-4)
        genome.eta, genome.copying = 0.0, 0.0  # and never learn or copy its way out of it
    eater.w2[-1, OUT_EAT] = 20.0  # ...except try to eat
    sim = Sim(params, 3, [eater, other])
    sim.ground.terrain[5, 5:7] = MEADOW
    sim.ground.food[5, 5] = 0.0
    sim.pop.x[:2], sim.pop.y[:2], sim.pop.heading[0] = (5, 6), (5, 5), 2
    sim.step()
    assert sim.tally.attacks == 1


def test_what_a_creature_learned_fades_back_toward_its_inborn_brain() -> None:
    params = small()
    genome = random_genome(np.random.default_rng(0), params)
    genome.eta = 0.0  # nothing new is learned, so only the forgetting acts
    sim = Sim(params, 3, [genome])
    sim.pop.w2[0] = sim.pop.w2_gene[0] + 1.0  # as if it had learned a lot
    sim.run(1000)
    gap = np.abs(sim.pop.w2[0] - sim.pop.w2_gene[0]).mean()
    assert 0.85 < gap < 0.95  # (1 - forget_rate) ** 1000 ~ 0.905


def test_a_creature_that_eats_when_food_is_there_learns_to_eat_more() -> None:
    params = replace(small(), founders=1)
    rng = np.random.default_rng(0)
    urges = []
    for eta in (0.0, 0.05):
        genome = random_genome(rng, params)
        genome.w2[:] = 0.0
        genome.w2[-1, 0], genome.w2[-1, 1:5] = 4.0, -4.0  # stays put; eating is a coin flip at first
        genome.w2[-1, 6:] = -4.0  # and does nothing else
        genome.eta, genome.brain_size, genome.copying = eta, 0, 0.0
        sim = Sim(params, 3, [genome])
        sim.ground.food[:] = 3.0
        sim.run(2000)
        urges.append(float(sim.pop.w2[0, -1, OUT_EAT]))
    assert urges[0] == 0.0 and urges[1] > 1.0


def test_a_slower_pace_stretches_every_life_but_keeps_real_time_actions() -> None:
    base = Params(size=16, founders=2, start=datetime(2026, 11, 21, 12, 0))
    slow = Sim(replace(base, pace=4.0), 1, None).params
    assert slow.pace == 1.0 and paced(slow) == slow  # applied once, never twice
    assert slow.metabolism == base.metabolism / 4 and slow.max_age_mean == base.max_age_mean * 4
    assert slow.mature_age == base.mature_age * 4 and slow.growth_rate[2] == base.growth_rate[2] / 4
    assert slow.bite == base.bite and slow.attack_damage == base.attack_damage / 4
