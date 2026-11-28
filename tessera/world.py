"""The ground and its plants: terrain from the seed, plant growth by terrain, season, daylight and weather."""
import math
from datetime import datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from tessera.config import DEEP, MEADOW, ROCK, SCRUB, SHALLOW, STEPS_PER_DAY, STEPS_PER_SECOND, Params

Grid = NDArray[np.float64]
IntGrid = NDArray[np.int64]


def _smooth_noise(rng: np.random.Generator, size: int, coarse: int) -> Grid:
    """Bilinear-upsampled random lattice: hills and valleys rather than salt and pepper."""
    lattice = rng.random((coarse + 1, coarse + 1))
    pos = np.linspace(0, coarse, size, endpoint=False)
    i = pos.astype(np.int64)
    f = pos - i
    fy, fx = f[:, None], f[None, :]
    a = lattice[i][:, i]
    b = lattice[i][:, i + 1]
    c = lattice[i + 1][:, i]
    d = lattice[i + 1][:, i + 1]
    out: Grid = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    return out


def make_terrain(rng: np.random.Generator, params: Params) -> IntGrid:
    elevation = (_smooth_noise(rng, params.size, 4) + 0.5 * _smooth_noise(rng, params.size, 9)
                 + 0.15 * rng.random((params.size, params.size)))
    cuts = np.quantile(elevation, np.cumsum(params.terrain_share)[:-1])
    terrain: IntGrid = np.searchsorted(cuts, elevation).astype(np.int64)
    return terrain


def season_factor(when: datetime) -> float:
    """1.0 at midsummer, about 0.2 at midwinter (a temperate northern climate)."""
    day = when.timetuple().tm_yday
    return 0.6 + 0.4 * math.cos(2 * math.pi * (day - 196) / 365)


def daylight(when: datetime) -> float:
    hour = when.hour + when.minute / 60
    return max(0.0, math.cos(2 * math.pi * (hour - 13) / 24))


def coldness(when: datetime) -> float:
    """0 on a summer day .. 1 on a midwinter night."""
    return (1 - daylight(when)) * min(1.0, max(0.0, 1.3 - season_factor(when)))


def clock(params: Params, step: int) -> datetime:
    return params.start + timedelta(seconds=step / STEPS_PER_SECOND)


def bloom_factor(params: Params, step: int) -> float:
    left = 1 - step / (params.bloom_days * STEPS_PER_DAY)
    return 1 + params.bloom_boost * max(0.0, left)


def make_bushes(rng: np.random.Generator, terrain: IntGrid, params: Params) -> NDArray[np.bool_]:
    """Small clusters on good ground: a centre plus its neighbours that are meadow or scrub."""
    bushes = np.zeros(terrain.shape, bool)
    good = np.argwhere((terrain == MEADOW) | (terrain == SCRUB))
    if len(good) == 0:
        return bushes
    for cy, cx in good[rng.choice(len(good), size=min(params.bush_clusters, len(good)), replace=False)]:
        for dy, dx in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
            y, x = cy + dy, cx + dx
            if 0 <= y < params.size and 0 <= x < params.size and terrain[y, x] in (MEADOW, SCRUB):
                bushes[y, x] = True
    return bushes


def season_band(params: Params, when: datetime) -> Grid:
    """Growth multiplier across the map: one side is lusher, and the lush side travels west to east over a year."""
    phase = when.timetuple().tm_yday / 365
    columns = np.cos(2 * math.pi * (np.arange(params.size) / params.size - phase))
    band: Grid = np.tile(1 + params.season_band * columns, (params.size, 1))
    return band


class Ground:
    def __init__(self, rng: np.random.Generator, params: Params) -> None:
        self.params = params
        self.terrain = make_terrain(rng, params)
        self.bushes = make_bushes(rng, self.terrain, params)
        self.cap: Grid = np.where(self.bushes, params.bush_food_cap, np.asarray(params.food_cap)[self.terrain])
        self.rate: Grid = np.where(self.bushes, params.bush_growth_rate, np.asarray(params.growth_rate)[self.terrain])
        self.food: Grid = self.cap * params.start_stock  # the Big Bang starts lush
        self.raining = False
        self.meat: Grid = np.zeros_like(self.food)
        self.scent: Grid = np.zeros_like(self.food)
        self.wet = np.isin(self.terrain, (DEEP, SHALLOW))
        padded = np.pad(self.wet, 1)
        # Where a creature can drink: in shallow water, or on dry land beside any water.
        self.drinkable = (self.terrain == SHALLOW) | ((self.terrain != DEEP) & (
            padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]))
        self.rocky = (self.terrain == ROCK).astype(np.float64)
        # Nature's state (see nature.py): all of it starts calm.
        self.fertility: Grid = np.ones_like(self.food)
        self.ash: Grid = np.zeros_like(self.food)  # 1 on fresh ash, fading to 0
        self.fire: IntGrid = np.zeros(self.terrain.shape, np.int64)  # steps a cell still burns
        self.flooded = np.zeros(self.terrain.shape, bool)
        self.floodable = (self.terrain != DEEP) & ~self.wet & self.drinkable  # dry land right beside water
        self.drought_left = 0  # steps
        self.cold_snap_left = 0
        self.flood_left = 0
        self.rain_hours = 0  # hours of rain in a row

    def drinkable_now(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = self.drinkable | self.flooded
        return out

    def weather_tick(self, rng: np.random.Generator) -> None:
        """Synthetic weather, rolled once a sim-hour; a live world can take real readings instead (weather.py)."""
        roll = rng.random()
        if self.raining:
            self.raining = roll >= self.params.rain_stop_per_hour
        else:
            self.raining = roll < self.params.rain_start_per_hour

    def grow(self, params: Params, step: int, trodden: NDArray[np.bool_]) -> None:
        when = clock(params, step)
        boost = season_factor(when) * (0.2 + 0.8 * daylight(when)) * bloom_factor(params, step)
        if self.drought_left > 0:
            boost *= params.drought_growth
        elif self.raining:
            boost *= params.rain_boost
        # Toward the cap; piles above the cap rot back down at the same rate. Nothing grows where a creature
        # stands (it's trodden on), so a spot can't feed someone forever without them ever moving.
        rate = self.rate * self.fertility * (1 + (params.ash_growth - 1) * self.ash)
        change = np.minimum(1.0, rate * boost * season_band(params, when)) * (self.cap - self.food)
        change[(trodden | (self.fire > 0)) & (change > 0)] = 0.0
        self.food += change
        self.food[self.flooded] = 0.0  # drowned

    def decay(self, params: Params) -> None:
        self.meat *= 1 - params.meat_rot
        self.scent *= 1 - params.scent_fade
