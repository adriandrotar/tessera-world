"""How varied the living are: species as clusters of similar genomes, and lines by recent ancestry."""
import numpy as np
from numpy.typing import NDArray

from tessera.creatures import Floats

SPECIES_DISTANCE = 15.0  # unrelated founders sit ~50 apart; separate drift reaches 15 in ~20 generations
LINE_DEPTH = 4  # a "line" is everyone sharing a great-great-grandparent
KIN_SCALE = 10.0  # gene distance at which kinship has fallen to ~0.6; unrelated creatures sit ~50 apart
CLAN_RADIUS = 2  # "near" = within two cells either way


def kinship(a: Floats, b: Floats) -> Floats:
    """0 (strangers) .. 1 (identical genes), row by row. The same signal a creature's kin sense gives it."""
    out: Floats = np.exp(-(np.linalg.norm(a - b, axis=-1) / KIN_SCALE) ** 2 / 2)
    return out


def kin_nearby(genes: Floats, x: NDArray[np.int64], y: NDArray[np.int64]) -> tuple[float, float]:
    """(mean kinship of creatures living near each other, mean kinship of all pairs). Clans: the first is higher."""
    n = len(genes)
    if n < 2:
        return 0.0, 0.0
    sq = np.sum(genes * genes, axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * genes @ genes.T, 0.0))
    kin = np.exp(-(dist / KIN_SCALE) ** 2 / 2)
    pairs = ~np.eye(n, dtype=bool)
    near = pairs & (np.maximum(np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])) <= CLAN_RADIUS)
    return (float(kin[near].mean()) if near.any() else 0.0), float(kin[pairs].mean())


def species_count(genes: Floats) -> int:
    """Single-linkage clusters: two creatures are kin if a chain of close relatives joins them."""
    n = len(genes)
    if n == 0:
        return 0
    sq = np.sum(genes * genes, axis=1)
    dist2 = sq[:, None] + sq[None, :] - 2 * genes @ genes.T
    close = dist2 < SPECIES_DISTANCE**2
    label = np.arange(n)
    while True:
        spread = np.where(close, label[None, :], n).min(axis=1)
        if np.array_equal(spread, label):
            return len(np.unique(label))
        label = np.minimum(label, spread)
        label = label[label]


def line_count(idents: list[int], parents: dict[int, int]) -> int:
    roots = set()
    for ident in idents:
        for _ in range(LINE_DEPTH):
            up = parents.get(ident, 0)
            if up == 0:
                break
            ident = up
        roots.add(ident)
    return len(roots)
