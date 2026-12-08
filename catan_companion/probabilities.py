"""Probability helpers for Catan events."""
from __future__ import annotations

from collections import Counter
from math import comb
from itertools import product

# Number of ways to roll each total with two dice (out of 36).
WAYS = {s: 6 - abs(s - 7) for s in range(2, 13)}


def roll_prob(total: int) -> float:
    return WAYS.get(total, 0) / 36


def pips(total: int) -> int:
    """Pips (dots) on a Catan number token."""
    return WAYS.get(total, 0)


def hex_production_per_roll(numbers: list[int]) -> float:
    """Expected number of resource cards produced per roll across given hex numbers."""
    return sum(roll_prob(n) for n in numbers)


def prob_hit_within(p: float, rolls: int) -> float:
    """P(event of per-roll probability p happens at least once in `rolls` rolls)."""
    return 1 - (1 - p) ** rolls


def prob_number_hit_within(numbers: list[int], rolls: int) -> float:
    """P(at least one of `numbers` is rolled within `rolls` rolls)."""
    p = min(1.0, hex_production_per_roll(numbers))
    return prob_hit_within(p, rolls)


def expected_rolls_until(numbers: list[int]) -> float:
    p = hex_production_per_roll(numbers)
    return 1 / p if p else float("inf")


def prob_no_hit_streak(numbers: list[int], rolls: int) -> float:
    return 1 - prob_number_hit_within(numbers, rolls)


def hypergeom_pmf(k: int, pop: int, successes: int, draws: int) -> float:
    if draws > pop or k < 0 or k > successes or draws - k > pop - successes:
        return 0.0
    return comb(successes, k) * comb(pop - successes, draws - k) / comb(pop, draws)


def prob_at_least(k: int, pop: int, successes: int, draws: int) -> float:
    return sum(hypergeom_pmf(i, pop, successes, draws) for i in range(k, min(draws, successes) + 1))


def dev_draw_prob(unseen: Counter, card: str, draws: int = 1, at_least: int = 1) -> float:
    """P(at least `at_least` of `card` among the next `draws` dev cards)."""
    pop = sum(unseen.values())
    return prob_at_least(at_least, pop, unseen.get(card, 0), min(draws, pop))


def prob_seven_before(target_number: int, max_rolls: int = 100) -> float:
    """P(target_number is rolled before a 7)."""
    pt, p7 = roll_prob(target_number), roll_prob(7)
    return pt / (pt + p7)


def dice_sum_distribution() -> dict[int, float]:
    return {s: roll_prob(s) for s in range(2, 13)}


def prob_discard(hand_size_dist: dict[int, float]) -> float:
    """P(a player with this hand-size distribution must discard on a 7), i.e. >7 cards."""
    return sum(p for n, p in hand_size_dist.items() if n > 7)


def prob_steal_resource(hand: dict[str, float] | Counter, resource: str) -> float:
    """P(a random steal from a known hand yields `resource`)."""
    n = sum(hand.values())
    return hand.get(resource, 0) / n if n else 0.0
