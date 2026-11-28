"""Creatures as columns of arrays (one row each), so a few thousand minds think in one numpy call.

A mind: senses + last thought -> hidden layer (recurrent) -> decisions (plastic: learned and copied during life).
Only the first brain_size hidden neurons are switched on, and each one costs energy. The genome holds the starting
weights, a learning rate, a lifespan, a colour, a brain size, a diet and how strongly it copies others. Learned and
copied habits are not inherited: only genes are.
"""
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tessera.config import N_OUTPUTS, N_SENSES, Params

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


@dataclass
class Genome:
    w1: Floats  # (N_SENSES + hidden, hidden)
    w2: Floats  # (hidden + 1, N_OUTPUTS); last row is the bias
    eta: float
    max_age: float
    colour: Floats  # (3,) in 0..1
    brain_size: int  # switched-on hidden neurons, 1..hidden
    diet: float  # 0 = plants only .. 1 = meat only
    copying: float  # how strongly it copies a neighbour that does well (|copying|)


def digestion(diet: Floats) -> tuple[Floats, Floats]:
    """(plant, meat) efficiency. A quarter circle: specialists get 1.0 of one food, generalists ~0.7 of both."""
    return np.cos(diet * math.pi / 2), np.sin(diet * math.pi / 2)


def random_genome(rng: np.random.Generator, params: Params) -> Genome:
    h = params.hidden
    low, high = params.founder_brain
    mean, spread = params.founder_diet
    return Genome(
        w1=rng.normal(0.0, 1.0, (N_SENSES + h, h)),
        w2=rng.normal(0.0, 1.0, (h + 1, N_OUTPUTS)),
        eta=float(rng.normal(0.0, params.eta_scale)),
        max_age=float(np.clip(rng.normal(params.max_age_mean, params.max_age_mean * 0.2), *params.max_age_range)),
        colour=rng.random(3),
        brain_size=int(rng.integers(low, high + 1)),
        diet=float(np.clip(rng.normal(mean, spread), 0.0, 1.0)),
        copying=float(rng.normal(0.0, params.copy_scale)),
    )


def _mutate_array(rng: np.random.Generator, params: Params, weights: Floats) -> Floats:
    hit = rng.random(weights.shape) < params.mutation_prob
    out: Floats = np.clip(weights + hit * rng.normal(0.0, params.mutation_scale, weights.shape),
                          -params.weight_limit, params.weight_limit)
    return out


def child_of(rng: np.random.Generator, params: Params, mother: Genome, father: Genome) -> Genome:
    """Each gene from one parent or the other (weights one by one), then small random mutations."""
    pick_w1 = rng.random(mother.w1.shape) < 0.5
    pick_w2 = rng.random(mother.w2.shape) < 0.5
    pick = rng.random(6) < 0.5
    eta = mother.eta if pick[0] else father.eta
    max_age = mother.max_age if pick[1] else father.max_age
    colour = mother.colour if pick[2] else father.colour
    brain = mother.brain_size if pick[3] else father.brain_size
    diet = mother.diet if pick[4] else father.diet
    copying = mother.copying if pick[5] else father.copying
    if rng.random() < params.mutation_prob:
        brain += int(rng.choice((-1, 1)))
    return Genome(
        w1=_mutate_array(rng, params, np.where(pick_w1, mother.w1, father.w1)),
        w2=_mutate_array(rng, params, np.where(pick_w2, mother.w2, father.w2)),
        eta=eta + float(rng.normal(0.0, params.eta_scale * 0.2)),
        max_age=float(np.clip(max_age * np.exp(rng.normal(0.0, 0.05)), *params.max_age_range)),
        colour=np.clip(colour + rng.normal(0.0, 0.03, 3), 0.0, 1.0),
        brain_size=int(np.clip(brain, 1, params.hidden)),
        diet=float(np.clip(diet + rng.normal(0.0, 0.03), 0.0, 1.0)),
        copying=copying + float(rng.normal(0.0, params.copy_scale * 0.2)),
    )


class Population:
    """Rows 0..n-1 are alive. Deaths compact the arrays; births append."""

    def __init__(self, params: Params) -> None:
        cap, h = params.capacity, params.hidden
        self.params = params
        self.n = 0
        self.ident: Ints = np.zeros(cap, np.int64)
        self.founder: Ints = np.zeros(cap, np.int64)
        self.mother: Ints = np.zeros(cap, np.int64)
        self.father: Ints = np.zeros(cap, np.int64)
        self.generation: Ints = np.zeros(cap, np.int64)
        self.born: Ints = np.zeros(cap, np.int64)
        self.x: Ints = np.zeros(cap, np.int64)
        self.y: Ints = np.zeros(cap, np.int64)
        self.heading: Ints = np.ones(cap, np.int64)  # 1..4 = N, E, S, W: where attacks and gifts go
        self.energy: Floats = np.zeros(cap)
        self.water: Floats = np.zeros(cap)
        self.delta: Floats = np.zeros(cap)  # last step's energy change, which the creature can feel
        self.expected: Floats = np.zeros(cap)  # running average of reward: learning follows surprise, not reward
        self.voice: Floats = np.zeros(cap)
        self.age: Ints = np.zeros(cap, np.int64)
        self.rested_at: Ints = np.zeros(cap, np.int64)  # the step from which it can attack again
        self.max_age: Floats = np.zeros(cap)
        self.eta: Floats = np.zeros(cap)
        self.colour: Floats = np.zeros((cap, 3))
        self.brain_size: Ints = np.zeros(cap, np.int64)
        self.diet: Floats = np.zeros(cap)
        self.copying: Floats = np.zeros(cap)
        self.last_move: Ints = np.zeros(cap, np.int64)  # what it did last step, which neighbours can see
        self.last_ate: Floats = np.zeros(cap)
        self.last_bit: Floats = np.zeros(cap)
        self.sick_left: Ints = np.zeros(cap, np.int64)  # steps of illness still to go
        self.immune: Floats = np.zeros(cap)  # 1 after surviving an illness, for life
        self.w1_gene: Floats = np.zeros((cap, N_SENSES + h, h))
        self.w2_gene: Floats = np.zeros((cap, h + 1, N_OUTPUTS))
        self.w2: Floats = np.zeros((cap, h + 1, N_OUTPUTS))  # decisions as learned so far this life
        self.trace: Floats = np.zeros((cap, h + 1, N_OUTPUTS))  # what it did lately, fading: what a reward credits
        self.hidden: Floats = np.zeros((cap, h))

    def columns(self) -> tuple[NDArray[np.generic], ...]:
        return (self.ident, self.founder, self.mother, self.father, self.generation, self.born, self.x, self.y,
                self.heading, self.energy, self.water, self.delta, self.expected, self.voice, self.age, self.rested_at,
                self.max_age, self.eta,
                self.colour, self.brain_size, self.diet, self.copying, self.last_move, self.last_ate, self.last_bit,
                self.sick_left, self.immune, self.w1_gene, self.w2_gene, self.w2, self.trace, self.hidden)

    def genome(self, row: int) -> Genome:
        return Genome(self.w1_gene[row].copy(), self.w2_gene[row].copy(), float(self.eta[row]),
                      float(self.max_age[row]), self.colour[row].copy(), int(self.brain_size[row]),
                      float(self.diet[row]), float(self.copying[row]))

    def genes(self) -> Floats:
        """Brain genes as one flat vector per creature, for kinship and species."""
        n = self.n
        out: Floats = np.concatenate([self.w1_gene[:n].reshape(n, -1), self.w2_gene[:n].reshape(n, -1)], axis=1)
        return out

    def add(self, genome: Genome, ident: int, founder: int, parents: tuple[int, int], generation: int, born: int,
            x: int, y: int, energy: float) -> int:
        if self.n >= self.params.capacity:
            raise OverflowError(f"population hit capacity {self.params.capacity}; raise Params.capacity")
        r = self.n
        self.ident[r], self.founder[r], (self.mother[r], self.father[r]) = ident, founder, parents
        self.generation[r], self.born[r] = generation, born
        self.x[r], self.y[r], self.heading[r] = x, y, 1
        self.energy[r], self.water[r], self.delta[r], self.voice[r], self.age[r] = energy, 1.0, 0.0, 0.0, 0
        self.expected[r] = 0.0
        self.max_age[r], self.eta[r], self.colour[r] = genome.max_age, genome.eta, genome.colour
        self.brain_size[r], self.diet[r], self.copying[r] = genome.brain_size, genome.diet, genome.copying
        self.last_move[r], self.last_ate[r], self.last_bit[r], self.sick_left[r], self.immune[r] = 0, 0.0, 0.0, 0, 0.0
        self.w1_gene[r], self.w2_gene[r], self.w2[r] = genome.w1, genome.w2, genome.w2
        self.trace[r] = 0.0
        self.hidden[r] = 0.0
        self.rested_at[r] = born
        self.n += 1
        return r

    def keep(self, alive: NDArray[np.bool_]) -> None:
        n = self.n
        m = int(alive.sum())
        for column in self.columns():
            column[:m] = column[:n][alive]
        self.n = m
