"""What each creature perceives this step, as one row of numbers (layout in config.N_SENSES' comment)."""
import numpy as np
from numpy.typing import NDArray

from tessera.config import HEAR_RANGE, MOVES, N_SENSES, SMELL_RANGE, Params
from tessera.creatures import Floats, Population
from tessera.diversity import kinship
from tessera.nature import felt_cold
from tessera.world import Grid, Ground, clock, daylight


def box_sum(grid: Grid, radius: int) -> Grid:
    """Sum over the (2r+1)x(2r+1) square around every cell, edges treated as empty."""
    padded = np.pad(grid, ((radius + 1, radius), (radius + 1, radius)))
    c = padded.cumsum(0).cumsum(1)
    w = 2 * radius + 1
    out: Grid = c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]
    return out


def _smell(field: Grid, x: NDArray[np.int64], y: NDArray[np.int64], dx: int, dy: int) -> Floats:
    far = np.pad(field, SMELL_RANGE)
    fx, fy = x + SMELL_RANGE, y + SMELL_RANGE
    out: Floats = sum((far[fy + d * dy, fx + d * dx] / d for d in range(2, SMELL_RANGE + 1)), np.zeros(len(x)))
    return out


def sense(params: Params, pop: Population, ground: Ground, occ: NDArray[np.int64], step: int) -> Floats:
    n = pop.n
    x, y = pop.x[:n], pop.y[:n]
    px, py = x + 1, y + 1  # into grids padded by one
    plants = np.tanh(ground.food)  # felt, not measured: a lush pile feels "plenty", not 3x
    meat = np.tanh(ground.meat)
    plants_p, meat_p = np.pad(plants, 1), np.pad(meat, 1)
    ground_p = np.pad(np.asarray(params.ground_sense)[ground.terrain], 1, constant_values=-1.0)
    occ_p = np.pad(occ, 1, constant_values=-1)
    scent = np.tanh(ground.scent)
    scent_p = np.pad(scent, 1)
    genes = pop.genes()
    when = clock(params, step)

    s = np.zeros((n, N_SENSES))
    s[:, 0] = 1.0
    s[:, 1] = plants[y, x]
    s[:, 2] = meat[y, x]
    for k, (dx, dy) in enumerate(MOVES[1:]):
        s[:, 3 + k] = plants_p[py + dy, px + dx]
        s[:, 7 + k] = meat_p[py + dy, px + dx]
        s[:, 11 + k] = ground_p[py + dy, px + dx]
        other = occ_p[py + dy, px + dx]
        here = other >= 0
        rows, them = np.flatnonzero(here), other[here]
        s[rows, 15 + k] = 1.0
        s[rows, 19 + k] = kinship(genes[rows], genes[them])
        s[rows, 23 + k] = pop.colour[them, 0] - pop.colour[them, 2]
        s[rows, 27 + k] = pop.energy[them] / params.energy_max
        s[rows, 51 + k] = pop.last_ate[them]  # what the neighbour did last step: the raw material of copying
        s[rows, 55 + k] = pop.last_move[them] > 0
        s[rows, 59 + k] = pop.last_bit[them]
        s[rows, 63] = np.maximum(s[rows, 63], pop.sick_left[them] > 0)
        s[:, 31 + k] = _smell(plants, x, y, dx, dy)
        s[:, 35 + k] = _smell(ground.wet.astype(np.float64), x, y, dx, dy)
        s[:, 40 + k] = scent_p[py + dy, px + dx]
    s[:, 39] = scent[y, x]

    voices = np.zeros_like(ground.food)
    voices[y, x] = pop.voice[:n]
    heard_sum = box_sum(voices, HEAR_RANGE)[y, x] - pop.voice[:n]
    heard_count = box_sum((occ >= 0).astype(np.float64), HEAR_RANGE)[y, x] - 1
    s[:, 44] = np.where(heard_count > 0, heard_sum / np.maximum(heard_count, 1), 0.0)

    s[:, 45] = pop.energy[:n] / params.energy_max
    s[:, 46] = pop.water[:n]
    s[:, 47] = pop.age[:n] / pop.max_age[:n]
    s[:, 48] = daylight(when)
    s[:, 49] = felt_cold(ground, params, when)
    s[:, 50] = np.tanh(pop.delta[:n] * params.reward_gain)
    s[:, 64] = pop.sick_left[:n] > 0
    s[:, 65] = box_sum((ground.fire > 0).astype(np.float64), 2)[y, x] > 0  # smoke: fire within two cells
    return s
