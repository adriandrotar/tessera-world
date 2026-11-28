from dataclasses import replace
from datetime import datetime

import numpy as np

from tessera import nature
from tessera.config import MEADOW, OUT_EAT, SHALLOW, Params
from tessera.creatures import Genome, random_genome
from tessera.sim import Sim
from tessera.world import coldness


def small(**changes: object) -> Params:
    return replace(Params(size=16, founders=2, start=datetime(2026, 11, 21, 12, 0)), **changes)  # type: ignore[arg-type]


def still(rng: np.random.Generator, params: Params, eats: bool) -> Genome:
    """Stays put and does nothing; eats every step, or eats on a coin flip."""
    genome = random_genome(rng, params)
    genome.w2[:] = 0.0
    genome.w2[-1, 1:5] = -4.0  # weights are capped at +-4: staying put ~99.9% of the time
    genome.w2[-1, 0] = 4.0
    genome.w2[-1, 6:] = -4.0
    genome.w2[-1, OUT_EAT] = 4.0 if eats else 0.0
    genome.brain_size, genome.eta, genome.copying = 1, 0.0, 0.0
    return genome


def side_by_side(params: Params, genomes: list[Genome]) -> Sim:
    sim = Sim(params, 3, genomes)
    sim.ground.terrain[:] = MEADOW
    sim.ground.wet[:] = False
    sim.ground.food[:] = 3.0
    sim.pop.x[:2], sim.pop.y[:2] = (5, 6), (5, 5)
    return sim


def test_illness_spreads_by_contact_and_survivors_are_immune() -> None:
    params = small(contagion=0.01, sick_steps=200, outbreak_per_hour=0.0)
    rng = np.random.default_rng(0)
    sim = side_by_side(params, [still(rng, params, True), still(rng, params, True)])
    sim.pop.sick_left[0] = params.sick_steps
    sim.run(150)
    assert sim.pop.sick_left[1] > 0  # caught it from the neighbour
    sim.run(500)
    assert sim.pop.immune[:2].tolist() == [1.0, 1.0] and not (sim.pop.sick_left[:2] > 0).any()
    assert any(e.detail == "outbreak over" for e in sim.events)


def test_outbreaks_come_far_more_often_to_a_crowded_world() -> None:
    params = small(founders=200)
    counts = []
    for crowd in (10, 150):
        sim = Sim(replace(params, founders=crowd), 1, None)
        rng = np.random.default_rng(0)
        outbreaks = 0
        for _ in range(2000):
            lines = nature.hourly(sim.ground, sim.pop, sim.params, rng, sim.params.start)
            outbreaks += sum(line.startswith("outbreak") for line in lines)
            sim.pop.sick_left[:] = 0
            sim.pop.immune[:] = 0
        counts.append(outbreaks)
    assert counts[1] > 20 * max(1, counts[0])


def test_fire_spreads_through_plants_not_water_and_leaves_ash() -> None:
    params = small(founders=1)
    sim = Sim(params, 3, None)
    g = sim.ground
    g.terrain[:] = MEADOW
    g.wet[:] = False
    g.food[:] = 1.0
    g.terrain[:, 8], g.wet[:, 8] = SHALLOW, True  # a stream down the middle
    g.fire[5, 2] = params.fire_steps
    for i in range(6000):
        nature.step(g, sim.pop, params, sim.rng, sim._occupancy(), i)
    burnt = g.ash > 0
    assert burnt[:, :8].sum() > 40 and not burnt[:, 9:].any()
    assert not g.fire.any()


def test_standing_in_fire_hurts() -> None:
    params = small()
    rng = np.random.default_rng(0)
    calm = side_by_side(params, [still(rng, params, True)] * 2)
    burning = side_by_side(params, [still(rng, params, True)] * 2)
    burning.ground.fire[5, 5] = 10_000
    calm.run(100)
    burning.run(100)
    assert burning.pop.energy[0] < calm.pop.energy[0] - 0.1


def test_grazing_bare_ground_wears_the_soil_out() -> None:
    params = small()
    rng = np.random.default_rng(0)
    sim = side_by_side(params, [still(rng, params, True), still(rng, params, True)])
    sim.ground.food[:] = 0.0
    sim.run(2000)
    assert sim.ground.fertility.min() < 0.95 and sim.ground.fertility.max() == 1.0  # worn only where they grazed


def test_a_cold_snap_makes_even_midday_cold() -> None:
    params = small()
    sim = Sim(params, 3, None)
    noon = datetime(2027, 1, 10, 13, 0)
    assert coldness(noon) == 0.0
    sim.ground.cold_snap_left = 100
    assert nature.felt_cold(sim.ground, params, noon) > 0.5


def test_a_copier_beside_a_creature_that_eats_well_learns_to_eat_more() -> None:
    urges = []
    for copying in (0.0, 0.05):
        params = small()
        rng = np.random.default_rng(0)
        model, learner = still(rng, params, True), still(rng, params, False)
        learner.copying = copying
        sim = side_by_side(params, [model, learner])
        sim.run(1000)
        urges.append(float(sim.pop.w2[1, -1, OUT_EAT]))
    assert urges[0] == 0.0 and urges[1] > 1.0
