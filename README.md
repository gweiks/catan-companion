# Catan Companion

A small Python toolkit for Settlers of Catan:

- **Card tracking** (`cards.py`): the 25-card development deck (what's played, what you hold, what's unseen) and the resource bank.
- **Probabilities** (`probabilities.py`): dice odds, chance a number hits within N rolls, expected production, hypergeometric dev-card draw odds, 7-before-N races.
- **Bayesian updater** (`bayes.py`): a generic `Belief` class plus `HandBelief`, a distribution over an opponent's exact resource hand updated from builds, public hand size, steals, and "they passed on building" evidence.

## Use

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/catan roll 8
.venv/bin/catan hit 6 8 --rolls 5
.venv/bin/catan dev --played knight knight --mine victory_point --draws 3
.venv/bin/pytest
```

```python
from catan_companion import HandBelief
h = HandBelief()
h.unknown_gain(4); h.observe_hand_size(4)
h.observe_passed_on("city", would_build_prob=0.9)
print(h.prob_can_afford("city"), h.expected_hand())
```

Ideas next: a live game-state CLI/web UI, longest-road/largest-army odds, trade-acceptance likelihood models.
