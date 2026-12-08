"""Command line interface: `catan <command>`."""
from __future__ import annotations

import argparse
from collections import Counter

from . import probabilities as P
from .cards import DevDeck, DEV_COUNTS
from .bayes import HandBelief


def cmd_roll(a):
    print(f"P(roll {a.n}) = {P.roll_prob(a.n):.4f}  ({P.pips(a.n)}/36)")


def cmd_hit(a):
    p = P.prob_number_hit_within(a.numbers, a.rolls)
    print(f"P(any of {a.numbers} within {a.rolls} rolls) = {p:.4f}")
    print(f"Expected cards per roll: {P.hex_production_per_roll(a.numbers):.4f}")
    print(f"Expected rolls until a hit: {P.expected_rolls_until(a.numbers):.2f}")


def cmd_dev(a):
    deck = DevDeck()
    for c in a.played or []:
        deck.played[c] += 1
    for c in a.mine or []:
        deck.own[c] += 1
    u = deck.unseen()
    print("Unseen dev cards:", dict(u), f"(total {sum(u.values())})")
    for card, p in deck.next_draw_probs().items():
        print(f"  next draw {card:15s} {p:.3f}")
    if a.draws > 1:
        for card in DEV_COUNTS:
            print(f"  >=1 {card} in {a.draws} draws: {P.dev_draw_prob(u, card, a.draws):.3f}")


def cmd_demo(a):
    h = HandBelief()
    h.gain({"brick": 1, "lumber": 1, "wool": 1, "grain": 1, "ore": 2})
    print("Start:", {k: round(v, 2) for k, v in h.expected_hand().items()})
    h.observe_hand_size(6)
    print("P(can afford a settlement):", round(h.prob_can_afford("settlement"), 3))


def cmd_seven(a):
    print(f"{a.players} players, {a.players - 1 + int(a.mine)} rolls before your next turn "
          f"(P(no 7) = {P.prob_no_seven(a.players - 1 + int(a.mine)):.3f})")
    print("hand  P(forced discard)  cards lost if one 7  expected lost")
    for r in P.seven_table(a.hands, a.players, a.mine):
        print(f"{r['hand']:>4}  {r['p_forced_discard']:>16.3f}  {r['cards_lost_if_one_seven']:>19}  {r['expected_cards_lost']:>13.2f}")


def cmd_play(a):
    from .play import run
    run()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("roll"); s.add_argument("n", type=int); s.set_defaults(f=cmd_roll)
    s = sub.add_parser("hit"); s.add_argument("numbers", type=int, nargs="+"); s.add_argument("--rolls", type=int, default=6); s.set_defaults(f=cmd_hit)
    s = sub.add_parser("dev"); s.add_argument("--played", nargs="*", choices=list(DEV_COUNTS)); s.add_argument("--mine", nargs="*", choices=list(DEV_COUNTS)); s.add_argument("--draws", type=int, default=1); s.set_defaults(f=cmd_dev)
    s = sub.add_parser("demo"); s.set_defaults(f=cmd_demo)
    s = sub.add_parser("seven"); s.add_argument("hands", type=int, nargs="*", default=list(range(4, 16))); s.add_argument("--players", type=int, default=4); s.add_argument("--mine", action="store_true", help="count your own roll too"); s.set_defaults(f=cmd_seven)
    s = sub.add_parser("play"); s.set_defaults(f=cmd_play)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
