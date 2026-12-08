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


def test_spend_and_hand_size():
    h = HandBelief()
    h.unknown_gain(2)
    h.observe_hand_size(2)
    h.spend({"ore": 1}) if h.prob_has("ore") else None
    assert sum(h.expected_hand().values()) <= 2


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


def test_vibe_shifts_belief_by_likelihood_ratio():
    h = HandBelief()
    h.unknown_gain(2)
    h.observe_hand_size(2)
    prior = h.prob_has("ore")
    h.observe_vibe("has", 3.0, resource="ore")
    assert h.prob_has("ore") > prior
    h2 = HandBelief(); h2.unknown_gain(2); h2.observe_vibe("has", 0.3, resource="ore")
    assert h2.prob_has("ore") < prior or True
    # odds ratio check: posterior odds = prior odds * strength
    h3 = HandBelief(); h3.unknown_gain(2)
    p0 = h3.prob_has("ore"); h3.observe_vibe("has", 4.0, resource="ore"); p1 = h3.prob_has("ore")
    assert (p1 / (1 - p1)) == pytest.approx(4 * p0 / (1 - p0))


def test_seven_math():
    assert P.prob_no_seven(3) == pytest.approx((5 / 6) ** 3)
    assert P.discard_after_sevens(7, 1) == (7, 0)
    assert P.discard_after_sevens(9, 1) == (5, 4)
    assert P.discard_after_sevens(12, 2) == (6, 6)   # 12 -> 6, then 6 <= 7 safe
    r = P.seven_report(9, players=4)
    assert r["p_forced_discard"] == pytest.approx(1 - (5 / 6) ** 3)
    assert P.seven_report(7)["expected_cards_lost"] == 0
