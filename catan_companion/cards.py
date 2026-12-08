"""Tracking resource cards and development cards."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

RESOURCES = ("brick", "lumber", "wool", "grain", "ore")
BANK_PER_RESOURCE = 19

DEV_COUNTS = {
    "knight": 14,
    "victory_point": 5,
    "road_building": 2,
    "year_of_plenty": 2,
    "monopoly": 2,
}

COSTS = {
    "road": {"brick": 1, "lumber": 1},
    "settlement": {"brick": 1, "lumber": 1, "wool": 1, "grain": 1},
    "city": {"grain": 2, "ore": 3},
    "dev_card": {"wool": 1, "grain": 1, "ore": 1},
}


@dataclass
class DevDeck:
    """Tracks the 25-card development deck from your point of view.

    `played` holds cards seen face up. `held` maps player -> count of dev cards
    bought but not yet revealed (unknown identity). Your own cards can be
    recorded with `own`, which removes them from the unknown pool.
    """

    played: Counter = field(default_factory=Counter)
    own: Counter = field(default_factory=Counter)
    held: Counter = field(default_factory=Counter)  # player -> hidden cards held
    bought: int = 0  # total dev cards drawn from the deck

    @property
    def total(self) -> int:
        return sum(DEV_COUNTS.values())

    def draw_own(self, card: str) -> None:
        self._check(card)
        self.own[card] += 1
        self.bought += 1

    def draw_other(self, player: str) -> None:
        self.held[player] += 1
        self.bought += 1

    def reveal(self, player: str, card: str) -> None:
        """A player plays a card face up (also use for your own plays)."""
        self._check(card)
        if player == "me":
            if self.own[card] <= 0:
                raise ValueError(f"you don't hold a {card}")
            self.own[card] -= 1
        else:
            if self.held[player] <= 0:
                raise ValueError(f"{player} has no hidden dev cards")
            self.held[player] -= 1
        self.played[card] += 1

    def _check(self, card: str) -> None:
        if card not in DEV_COUNTS:
            raise ValueError(f"unknown dev card {card!r}; options: {list(DEV_COUNTS)}")

    def unseen(self) -> Counter:
        """Cards whose identity you don't know: still in deck or in others' hands."""
        c = Counter(DEV_COUNTS)
        for k in DEV_COUNTS:
            c[k] -= self.played[k] + self.own[k]
        return c

    @property
    def deck_remaining(self) -> int:
        return self.total - self.bought

    @property
    def hidden_in_hands(self) -> int:
        return sum(self.held.values())

    def next_draw_probs(self) -> dict[str, float]:
        """P(next card drawn is each type), given what you can see."""
        u = self.unseen()
        n = sum(u.values())
        return {k: v / n for k, v in u.items() if n} if n else {}


@dataclass
class ResourceBank:
    """Bank supply of each resource (19 each), updated as cards leave/return."""

    supply: Counter = field(default_factory=lambda: Counter({r: BANK_PER_RESOURCE for r in RESOURCES}))

    def give(self, resource: str, n: int = 1) -> None:
        self.supply[resource] -= n

    def take(self, resource: str, n: int = 1) -> None:
        self.supply[resource] += n

    def scarce(self, below: int = 5) -> list[str]:
        return [r for r in RESOURCES if self.supply[r] < below]
