"""Every tunable number in one place. Phase 0 exists to tune these; behaviour is never tuned, only the world."""
from dataclasses import dataclass, replace
from datetime import datetime

STEPS_PER_SECOND = 2
STEPS_PER_HOUR = 3600 * STEPS_PER_SECOND
STEPS_PER_DAY = 24 * STEPS_PER_HOUR

# Terrain kinds, low ground to high ground.
DEEP, SHALLOW, MEADOW, SCRUB, ROCK = 0, 1, 2, 3, 4
TERRAIN_NAMES = ("deep", "shallow", "meadow", "scrub", "rock")

# What a creature senses, in this order (see senses.py):
#   bias; plants here; meat here; plants N/E/S/W; meat N/E/S/W; ground N/E/S/W;
#   neighbour N/E/S/W: present, kinship, colour, strength (energy);
#   plant smell N/E/S/W; water smell N/E/S/W (2-5 cells away, nearer counts more);
#   scent here; scent N/E/S/W; voices heard nearby;
#   energy; water in the body; age; daylight; cold; last energy change;
#   neighbour N/E/S/W last step: ate, moved, bit someone; a sick neighbour; feeling sick; fire nearby.
N_SENSES = 66
SMELL_RANGE = 5
HEAR_RANGE = 2
# What a creature can do: move scores (stay, N, E, S, W), eat/drink, mate, attack, give, voice, mark.
N_OUTPUTS = 11
OUT_EAT, OUT_MATE, OUT_ATTACK, OUT_GIVE, OUT_VOICE, OUT_MARK = 5, 6, 7, 8, 9, 10
MOVES = ((0, 0), (0, -1), (1, 0), (0, 1), (-1, 0))  # (dx, dy) for stay, N, E, S, W


@dataclass(frozen=True)
class Params:
    size: int
    founders: int
    start: datetime
    hidden: int = 16  # the most neurons a brain can grow; brain_size (a gene) says how many are switched on
    capacity: int = 4000

    # Terrain share by elevation, lowest first (deep, shallow, meadow, scrub, rock).
    terrain_share: tuple[float, ...] = (0.12, 0.10, 0.42, 0.21, 0.15)
    food_cap: tuple[float, ...] = (0.0, 0.2, 1.0, 0.4, 0.05)
    growth_rate: tuple[float, ...] = (0.0, 0.000125, 0.000167, 0.0001, 0.000033)  # per step, toward the cap
    move_cost: tuple[float, ...] = (0.0, 0.00025, 0.0, 0.000017, 0.0002)  # extra energy to step onto it
    ground_sense: tuple[float, ...] = (-1.0, -0.3, 0.0, -0.1, -0.6)  # what a creature feels looking at it

    energy_max: float = 2.0
    founder_energy: float = 1.0
    metabolism: float = 0.000033  # per step: a full creature that never eats starves in ~8 hours
    brain_cost: float = 0.0000002  # per neuron per step (16 ~ +10% metabolism); at 5x this, brains shrank to 1-3
    move_base_cost: float = 0.000017
    bite: float = 0.01
    eat_cost: float = 0.00002  # trying to eat costs a little, so nibbling bare ground isn't free
    carcass_meat: float = 0.5  # a body leaves this much meat, plus whatever energy it still had
    meat_rot: float = 0.000008  # per step: meat halves in ~12 hours

    # Water: a full body dries out in ~16 hours. Drinking happens when eating while in or next to water.
    thirst: float = 0.0000087
    drink: float = 0.02

    # Cold: winter nights cost extra, less for each creature or rock next to you.
    cold_cost: float = 0.000016
    shelter_per_neighbour: float = 0.5

    # Two parents: both must want young, be grown, fed and watered, and stand side by side.
    repro_energy: float = 1.3
    repro_cost: float = 0.45  # each parent
    child_energy: float = 0.7
    mature_age: int = 43_200  # steps (6 hours)
    juvenile_age: int = 21_600  # newborns digest poorly at first, reaching full strength over 3 hours
    juvenile_floor: float = 0.4
    max_age_mean: float = 240_000  # steps (~33 h); a gene, mutates
    max_age_range: tuple[float, float] = (60_000, 1_000_000)

    attack_damage: float = 0.03
    attack_cost: float = 0.01  # a plant-eater loses energy by attacking; only a meat-eater profits
    attack_yield: float = 0.8  # share of drained energy an attacker can digest (times its meat efficiency)
    give_amount: float = 0.03  # small and often: feeding young is a habit, not a lump sum
    # After an attack a creature needs this long before the next one (5 minutes). Without it, with a decision twice a
    # second, any small urge to attack fired many times an hour, and half the founders died in 12 hours. Gifts need no
    # rest: newborns starve within about an hour on grazed ground, and only steady feeding can save them.
    attack_rest: int = 600
    # How attacks happen. False: a separate urge to attack. True: there is no attack urge; a creature trying to eat on
    # bare ground bites whoever it faces instead, so killing starts as a hungry accident.
    bite_from_hunger: bool = True
    # Big actions need a strong urge (the brain's output must clear this before the odds pass 50%). Without it,
    # random founders attacked whoever stood next to them half the time and 295 of 300 died within 6 hours.
    attack_threshold: float = 4.0  # at 3.0 a third of the founders were still beaten to death in 5 hours
    give_threshold: float = 3.0
    mark_threshold: float = 2.0
    mark_cost: float = 0.000005  # at 0.00005 a creature that marked constantly starved in under 2 hours
    scent_fade: float = 0.0001  # per step: scent halves in ~1 hour

    mutation_prob: float = 0.1
    mutation_scale: float = 0.3
    weight_limit: float = 4.0
    eta_scale: float = 0.05  # founders' learning rates are drawn around zero with this spread
    reward_gain: float = 200.0  # energy change -> "reward" signal for learning
    expect_rate: float = 0.001  # how fast the expected reward follows the real one (~17 min memory)
    forget_rate: float = 0.0001  # per step, learned weights relax back toward the inborn ones (~3 h)
    trace_decay: float = 0.9  # a reward credits what was done over the last few seconds, the latest most
    founder_brain: tuple[int, int] = (3, 8)  # founders switch on this many neurons (inclusive range)
    founder_diet: tuple[float, float] = (0.1, 0.1)  # mean and spread: founders mostly eat plants

    bloom_days: float = 5.0  # a growth boost after the Big Bang would fade to nothing over this long
    bloom_boost: float = 0.0  # off: a regrowth boost rewarded sitting still, a habit that died with the bloom
    start_stock: float = 3.0  # the Big Bang leaves the land lush: this many times the normal plant cover, rotting down
    bush_clusters: int = 10  # fruit bushes: rare rich spots that get stripped and recover
    bush_food_cap: float = 3.0
    bush_growth_rate: float = 0.0007
    season_band: float = 0.5  # growth varies across the map by this much, and the lush side moves over the year
    rain_boost: float = 1.4
    synthetic_weather: bool = True  # False when rain comes from a real place's weather (see weather.py)
    rain_start_per_hour: float = 0.08
    rain_stop_per_hour: float = 0.3

    allow_reproduction: bool = True
    # How slowly life runs, against the real clock: hunger, thirst, cold, ageing, growing up, plants, rot, soil and
    # illness all take this many times longer, so the world's balance is unchanged but every life lasts longer.
    # Weather, seasons, day and night, disasters and single actions (a bite of food, a step) keep real time. Blows are
    # softened by the same factor: at pace 4 with blows at full strength, killing outpace births 2-3 to 1, the
    # median life was 2 hours and winter worlds fell to 7 creatures.
    # Sim applies it once at the Big Bang (see paced). Live worlds default to 4: lives of about a day, elders of a
    # week or more, still about 14 generations a month.
    pace: float = 1.0

    # Culture: a creature that sees a neighbour doing well nudges its own habits toward what that neighbour just did
    # (where it went, whether it ate). How strongly is a gene (|copying|); learned habits are never inherited, so
    # knowledge only passes on by being copied.
    copy_scale: float = 0.05  # founders' copying rates are drawn around zero with this spread

    # Nature runs itself: every event below is rolled from the world's own seed, or caused by what creatures do.
    # Disease: outbreaks are likelier the more crowded the world; it spreads by contact; survivors are immune.
    outbreak_per_hour: float = 0.01  # at a crowding of `crowd_density` creatures per land cell; scales with its square
    crowd_density: float = 0.15
    contagion: float = 0.0005  # per step, per sick neighbour
    sick_steps: int = 7200  # an illness lasts an hour
    sick_cost: float = 0.00005  # per step while sick: more than doubles the cost of living
    # Soil: land grazed bare grows back slower for a while (overgrazing), then recovers when left alone.
    exhaust_per_bite: float = 0.00005  # fertility lost each time a nearly bare cell is grazed
    soil_recovery: float = 0.000005  # per step, back toward full fertility (~8 days from the floor)
    fertility_floor: float = 0.5
    # Drought: mostly in summer. Plants grow at a quarter speed and rain does nothing.
    drought_per_hour: float = 0.0008  # at the height of summer; scales with the season
    drought_days: tuple[float, float] = (2.0, 7.0)
    drought_growth: float = 0.25
    # Wildfire: only in a drought. It spreads through dry plants and burns whoever stands in it; ash then makes the
    # ground regrow faster for a few days.
    fire_per_hour: float = 0.01  # while a drought lasts
    fire_spread: float = 0.35  # chance per burning neighbour, every 30 s, for a cell with enough plants to burn
    fire_steps: int = 600  # a cell burns for 5 minutes
    fire_damage: float = 0.002  # per step standing in fire
    ash_days: float = 4.0
    ash_growth: float = 2.0  # growth multiplier on fresh ash, fading over ash_days
    # Cold snap: mostly in winter. The cold doubles and lingers through the day.
    cold_snap_per_hour: float = 0.001  # at the depth of winter; scales with the season
    cold_snap_days: tuple[float, float] = (1.0, 4.0)
    cold_snap_factor: float = 2.0
    # Flood: after long rain, low ground beside water floods for a while; plants there drown.
    flood_rain_hours: int = 6  # it must have rained this many hours in a row
    flood_per_hour: float = 0.01  # each further hour of rain after that (about 3 floods a year)
    flood_hours: tuple[float, float] = (12.0, 36.0)


def paced(params: Params) -> Params:
    """The same world with life slowed by params.pace; the result has pace 1, so it is never slowed twice."""
    k = params.pace
    if k == 1.0:
        return params
    lo, hi = params.max_age_range
    return replace(
        params, pace=1.0,
        growth_rate=tuple(r / k for r in params.growth_rate), move_cost=tuple(c / k for c in params.move_cost),
        metabolism=params.metabolism / k, brain_cost=params.brain_cost / k, move_base_cost=params.move_base_cost / k,
        eat_cost=params.eat_cost / k, meat_rot=params.meat_rot / k, thirst=params.thirst / k,
        cold_cost=params.cold_cost / k, mark_cost=params.mark_cost / k, bush_growth_rate=params.bush_growth_rate / k,
        mature_age=round(params.mature_age * k), juvenile_age=round(params.juvenile_age * k),
        max_age_mean=params.max_age_mean * k, max_age_range=(lo * k, hi * k),
        sick_steps=round(params.sick_steps * k), sick_cost=params.sick_cost / k,
        soil_recovery=params.soil_recovery / k, attack_damage=params.attack_damage / k,
        attack_cost=params.attack_cost / k)
