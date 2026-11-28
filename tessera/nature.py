"""Nature runs itself: droughts, wildfires, cold snaps, floods, worn-out soil and disease.

Nothing here is ever triggered by hand. Each event is rolled from the world's own random stream, weighted by the
season, the weather, or what the creatures have done (crowding brings disease, overgrazing wears out the soil).
Every start and end is returned as a line for the event log.
"""
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from tessera.config import DEEP, MOVES, STEPS_PER_DAY, STEPS_PER_HOUR, Params
from tessera.creatures import Floats, Population
from tessera.world import Ground, coldness, season_factor

FIRE_TICK = 60  # steps between fire spreading (30 s)


def summer_weight(when: datetime) -> float:
    """0 at midwinter .. 1 at midsummer."""
    return (season_factor(when) - 0.2) / 0.8


def felt_cold(ground: Ground, params: Params, when: datetime) -> float:
    """How cold it is, 0..1: the season's cold, doubled during a cold snap and lingering through the day."""
    cold = coldness(when)
    if ground.cold_snap_left > 0:
        winter_night = min(1.0, max(0.0, 1.3 - season_factor(when)))
        cold = min(1.0, params.cold_snap_factor * max(cold, 0.5 * winter_night))
    return cold


def neighbour_rows(occ: NDArray[np.int64], x: NDArray[np.int64], y: NDArray[np.int64]) -> NDArray[np.int64]:
    """(n, 4): the row of the creature N/E/S/W of each one, or -1."""
    occ_p = np.pad(occ, 1, constant_values=-1)
    out: NDArray[np.int64] = np.stack([occ_p[y + 1 + dy, x + 1 + dx] for dx, dy in MOVES[1:]], axis=1)
    return out


def _land_cells(ground: Ground) -> int:
    return int((ground.terrain != DEEP).sum())


def hourly(ground: Ground, pop: Population, params: Params, rng: np.random.Generator, when: datetime) -> list[str]:
    """Rolls for anything new to begin. Returns log lines."""
    events: list[str] = []
    summer = summer_weight(when)
    winter = 1.0 - summer
    if ground.drought_left == 0 and rng.random() < params.drought_per_hour * summer**2:
        days = float(rng.uniform(*params.drought_days))
        ground.drought_left = int(days * STEPS_PER_DAY)
        ground.flood_left, ground.flooded[:] = 0, False
        events.append(f"drought begins ({days:.1f} days)")
    if ground.drought_left > 0 and rng.random() < params.fire_per_hour:
        dry = np.argwhere((ground.food > 0.3) & ~ground.wet & (ground.fire == 0))
        if len(dry):
            cy, cx = dry[rng.integers(len(dry))]
            ground.fire[cy, cx] = params.fire_steps
            ground.food[cy, cx] = 0.0
            events.append(f"wildfire starts at ({int(cx)}, {int(cy)})")
    if ground.cold_snap_left == 0 and rng.random() < params.cold_snap_per_hour * winter**2:
        days = float(rng.uniform(*params.cold_snap_days))
        ground.cold_snap_left = int(days * STEPS_PER_DAY)
        events.append(f"cold snap begins ({days:.1f} days)")
    ground.rain_hours = ground.rain_hours + 1 if ground.raining else 0
    if (ground.flood_left == 0 and ground.drought_left == 0 and ground.rain_hours >= params.flood_rain_hours
            and rng.random() < params.flood_per_hour):
        hours = float(rng.uniform(*params.flood_hours))
        ground.flood_left = int(hours * STEPS_PER_HOUR)
        ground.flooded[:] = ground.floodable
        events.append(f"flood: low ground beside the water goes under ({hours:.0f} hours)")
    n = pop.n
    if n and not (pop.sick_left[:n] > 0).any():
        density = n / max(1, _land_cells(ground))
        odds = min(0.5, params.outbreak_per_hour * (density / params.crowd_density) ** 2)
        open_to_it = np.flatnonzero(pop.immune[:n] == 0)
        if len(open_to_it) and rng.random() < odds:
            row = int(open_to_it[rng.integers(len(open_to_it))])
            pop.sick_left[row] = params.sick_steps
            events.append(f"outbreak: {int(pop.ident[row])} falls ill ({n} alive)")
    return events


def step(ground: Ground, pop: Population, params: Params, rng: np.random.Generator, occ: NDArray[np.int64],
         step_no: int) -> list[str]:
    """Moves everything already under way on by one step. Returns log lines."""
    events: list[str] = []
    for name, ending in (("drought_left", "drought ends"), ("cold_snap_left", "cold snap ends"),
                         ("flood_left", "flood recedes")):
        left = getattr(ground, name)
        if left > 0:
            setattr(ground, name, left - 1)
            if left == 1:
                events.append(ending)
                if name == "flood_left":
                    ground.flooded[:] = False

    if ground.fire.any():
        burning = ground.fire > 0
        ground.fire[burning] -= 1
        ground.ash[burning & (ground.fire == 0)] = 1.0
        if step_no % FIRE_TICK == 0:
            lit = np.pad(ground.fire > 0, 1).astype(np.int64)
            near = sum(lit[1 + dy:lit.shape[0] - 1 + dy, 1 + dx:lit.shape[1] - 1 + dx] for dx, dy in MOVES[1:])
            fuel = (ground.food > 0.2) & ~ground.wet & ~ground.flooded & (ground.fire == 0)
            catch = fuel & (rng.random(ground.food.shape) < 1 - (1 - params.fire_spread) ** near)
            ground.fire[catch] = params.fire_steps
            ground.food[catch] = 0.0
        if not ground.fire.any():
            events.append("wildfire burns out")
    ground.ash = np.maximum(0.0, ground.ash - 1 / (params.ash_days * STEPS_PER_DAY))
    ground.fertility += params.soil_recovery * (1 - ground.fertility)

    n = pop.n
    sick = pop.sick_left[:n] > 0
    if sick.any():
        rows = neighbour_rows(occ, pop.x[:n], pop.y[:n])
        sick_near = np.where(rows >= 0, sick[np.maximum(rows, 0)], False).sum(axis=1)
        open_to_it = ~sick & (pop.immune[:n] == 0) & (sick_near > 0)
        caught = open_to_it & (rng.random(n) < 1 - (1 - params.contagion) ** sick_near)
        pop.sick_left[:n][sick] -= 1
        pop.immune[:n][sick & (pop.sick_left[:n] == 0)] = 1.0
        pop.sick_left[:n][caught] = params.sick_steps
        if not (pop.sick_left[:n] > 0).any():
            events.append("outbreak over")
    return events


def sick_neighbour(pop: Population, rows: NDArray[np.int64]) -> Floats:
    n = pop.n
    sick = pop.sick_left[:n] > 0
    out: Floats = np.asarray(np.where(rows >= 0, sick[np.maximum(rows, 0)], False).any(axis=1), dtype=np.float64)
    return out
