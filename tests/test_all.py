import pytest
from collections import Counter
from catan_companion import DevDeck, HandBelief, Belief
from catan_companion import probabilities as P


def test_dice():
    assert P.roll_prob(7) == pytest.approx(6 / 36)
    assert sum(P.dice_sum_distribution().values()) == pytest.approx(1)


def test_hit_within():
    assert P.prob_number_hit_within([6, 8], 1) == pytest.approx(10 / 36)


def test_seven_race():
    assert P.prob_seven_before(6) == pytest.approx(5 / 11)


def test_dev_deck():
    d = DevDeck()
    d.played["knight"] += 3
    d.draw_own("victory_point")
    u = d.unseen()
    assert sum(u.values()) == 21
    assert d.next_draw_probs()["knight"] == pytest.approx(11 / 21)
    assert P.dev_draw_prob(u, "victory_point", draws=21) == pytest.approx(1.0)


def test_reveal_requires_card():
    d = DevDeck()
    with pytest.raises(ValueError):
        d.reveal("bob", "knight")


def test_bayes_generic():
    b = Belief({"fair": 0.5, "loaded": 0.5})
    b.update(lambda h: 0.5 if h == "fair" else 0.9)
    assert b.p["loaded"] == pytest.approx(0.9 / 1.4)


def test_hand_passed_on():
    h = HandBelief({"brick": 1, "lumber": 1, "wool": 1, "grain": 1})
    h.unknown_gain(1)
    before = h.prob_can_afford("settlement")
    assert before == pytest.approx(1.0)
    h.observe_passed_on("settlement", 0.9)
    assert h.prob_can_afford("settlement") == pytest.approx(1.0)  # certain hands can't be excluded entirely


def test_spend_and_hand_size():
    h = HandBelief()
    h.unknown_gain(2)
    h.observe_hand_size(2)
    h.spend({"ore": 1}) if h.prob_has("ore") else None
    assert sum(h.expected_hand().values()) <= 2


def test_passed_on_lowers_affordability():
    h = HandBelief()
    h.unknown_gain(4)
    h.observe_hand_size(4)
    before = h.prob_can_afford("settlement")
    h.observe_passed_on("settlement", 0.9)
    assert 0 < h.prob_can_afford("settlement") < before


def test_spend_impossible_raises():
    with pytest.raises(ValueError):
        HandBelief().spend({"ore": 1})


def test_steal_conserves_mass_and_size():
    h = HandBelief({"ore": 2, "grain": 1})
    h.unknown_steal_out()
    assert sum(h.b.p.values()) == pytest.approx(1)
    assert sum(h.expected_hand().values()) == pytest.approx(2)
    assert h.prob_has("grain") == pytest.approx(2 / 3)  # grain survives unless it was the one stolen


def test_build_exact():
    h = HandBelief({"brick": 1, "lumber": 1, "wool": 1, "grain": 1, "ore": 1})
    h.build("settlement")
    assert h.expected_hand()["ore"] == pytest.approx(1)
    assert h.expected_hand()["brick"] == pytest.approx(0)


def test_dev_hypergeometric_values():
    from collections import Counter
    from catan_companion.cards import DEV_COUNTS
    u = Counter(DEV_COUNTS)
    assert P.dev_draw_prob(u, "knight", 3, 2) == pytest.approx(0.5935, abs=1e-3)
    assert sum(P.hypergeom_pmf(k, 25, 14, 3) for k in range(4)) == pytest.approx(1)
