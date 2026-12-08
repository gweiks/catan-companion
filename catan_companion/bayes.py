"""Bayesian belief updating about opponents' hidden information.

`Belief` is a generic discrete distribution with Bayes' rule updates.
`HandBelief` keeps a distribution over an opponent's exact resource hand
(a tuple of counts in RESOURCES order) and updates it from observed actions.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Callable, Hashable

from .cards import RESOURCES, COSTS


class Belief:
    """Discrete distribution over hypotheses, updated by Bayes' rule."""

    def __init__(self, prior: dict[Hashable, float]):
        total = sum(prior.values())
        if total <= 0:
            raise ValueError("prior must have positive mass")
        self.p = {h: v / total for h, v in prior.items()}

    @classmethod
    def uniform(cls, hypotheses) -> "Belief":
        hs = list(hypotheses)
        return cls({h: 1 for h in hs})

    def update(self, likelihood: Callable[[Hashable], float]) -> "Belief":
        """posterior(h) ∝ prior(h) * P(evidence | h). Mutates and returns self."""
        post = {h: v * likelihood(h) for h, v in self.p.items()}
        z = sum(post.values())
        if z <= 0:
            raise ValueError("evidence has zero probability under every hypothesis")
        self.p = {h: v / z for h, v in post.items() if v > 0}
        return self

    def prob(self, pred: Callable[[Hashable], bool]) -> float:
        return sum(v for h, v in self.p.items() if pred(h))

    def map(self):
        return max(self.p, key=self.p.get)

    def top(self, n: int = 5):
        return sorted(self.p.items(), key=lambda kv: -kv[1])[:n]


def _vec(d: dict[str, int]) -> tuple[int, ...]:
    return tuple(d.get(r, 0) for r in RESOURCES)


def _add(a, b, sign=1):
    return tuple(x + sign * y for x, y in zip(a, b))


class HandBelief:
    """Belief over one opponent's exact resource hand.

    Starts from a known hand (default empty, which is true at game start after
    setup is accounted for with `gain`). Known changes are applied exactly;
    unknown ones (steals by others, hidden trades) spread the distribution.
    """

    def __init__(self, hand: dict[str, int] | None = None):
        self.b = Belief({_vec(hand or {}): 1.0})

    # ---- exact, observed changes ----
    def gain(self, cards: dict[str, int]) -> None:
        v = _vec(cards)
        self.b = Belief({_add(h, v): p for h, p in self.b.p.items()})

    def spend(self, cards: dict[str, int]) -> None:
        """Cards visibly leave the hand (build, trade away, discard of known cards).
        Hypotheses that couldn't afford it get zero weight (Bayes update)."""
        v = _vec(cards)
        self.b.update(lambda h: 1.0 if all(x >= y for x, y in zip(h, v)) else 0.0)
        self.b = Belief({_add(h, v, -1): p for h, p in self.b.p.items()})

    def build(self, item: str) -> None:
        self.spend(COSTS[item])

    # ---- evidence without a visible change ----
    def could_afford(self, cost: dict[str, int]) -> float:
        v = _vec(cost)
        return self.b.prob(lambda h: all(x >= y for x, y in zip(h, v)))

    def observe_discard_count(self, n: int, hand_size_before: int | None = None) -> None:
        """They discarded n cards on a 7 → hand had >7 cards (>= 2n). Needs hand_size_before."""
        if hand_size_before is not None:
            self.b.update(lambda h: 1.0 if sum(h) == hand_size_before else 0.0)

    def observe_vibe(self, claim: str, strength: float = 2.0, resource: str | None = None,
                     at_least: int = 1, item: str | None = None) -> None:
        """Subjective read ("they look happy / nervous / sandbagging").

        Treat the vibe as weak evidence for a claim about their hand, expressed as a
        likelihood ratio `strength`: P(vibe | claim true) / P(vibe | claim false).
        strength 1 = no information, 2-3 = a decent tell, <1 = evidence against.
        Claims: "has" (needs `resource`, `at_least`) or "can_afford" (needs `item`).
        """
        if strength <= 0:
            raise ValueError("strength must be positive")
        if claim == "has":
            i = RESOURCES.index(resource)
            holds = lambda h: h[i] >= at_least
        elif claim == "can_afford":
            v = _vec(COSTS[item])
            holds = lambda h: all(x >= y for x, y in zip(h, v))
        else:
            raise ValueError("claim must be 'has' or 'can_afford'")
        self.b.update(lambda h: strength if holds(h) else 1.0)

    def observe_hand_size(self, size: int) -> None:
        """The hand size is public in Catan; condition on it."""
        self.b.update(lambda h: 1.0 if sum(h) == size else 0.0)

    def stolen_from(self, resource: str) -> None:
        """You saw a specific resource stolen (e.g. you were the thief). Exact."""
        self.spend({resource: 1})

    def unknown_steal_out(self) -> None:
        """A random card left this hand but you don't know which: the loss is
        distributed proportionally to what they hold."""
        new: dict[tuple, float] = {}
        for h, p in self.b.p.items():
            n = sum(h)
            if n == 0:
                continue
            for i, c in enumerate(h):
                if c:
                    nh = list(h)
                    nh[i] -= 1
                    new[tuple(nh)] = new.get(tuple(nh), 0) + p * c / n
        self.b = Belief(new)

    def unknown_gain(self, k: int = 1, weights: dict[str, float] | None = None) -> None:
        """They gained k unknown cards (e.g. stole from someone you can't see, or
        unknown production). Spreads over resources with `weights` (default uniform)."""
        w = [(weights or {}).get(r, 1.0) for r in RESOURCES]
        tw = sum(w)
        for _ in range(k):
            new: dict[tuple, float] = {}
            for h, p in self.b.p.items():
                for i, wi in enumerate(w):
                    nh = list(h)
                    nh[i] += 1
                    new[tuple(nh)] = new.get(tuple(nh), 0) + p * wi / tw
            self.b = Belief(new)

    def collapse_over(self, max_hypotheses: int = 5000) -> None:
        """Prune the least likely hands to keep things fast."""
        if len(self.b.p) > max_hypotheses:
            keep = sorted(self.b.p.items(), key=lambda kv: -kv[1])[:max_hypotheses]
            self.b = Belief(dict(keep))

    # ---- queries ----
    def expected_hand(self) -> dict[str, float]:
        out = {r: 0.0 for r in RESOURCES}
        for h, p in self.b.p.items():
            for r, c in zip(RESOURCES, h):
                out[r] += p * c
        return out

    def prob_has(self, resource: str, at_least: int = 1) -> float:
        i = RESOURCES.index(resource)
        return self.b.prob(lambda h: h[i] >= at_least)

    def prob_can_afford(self, item: str) -> float:
        return self.could_afford(COSTS[item])
