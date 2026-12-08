"""Interactive demo: track opponents' hands and the dev deck as a game unfolds."""
from __future__ import annotations

import shlex

from .bayes import HandBelief
from .cards import DevDeck, DEV_COUNTS, RESOURCES, COSTS
from . import probabilities as P

HELP = """Commands (resources: brick lumber wool grain ore; dev: knight victory_point road_building year_of_plenty monopoly)
  players A B C           set opponents (do this first)
  gain A ore 2 grain 1    A visibly gains cards (roll production, trade)
  lose A ore 1            A visibly loses cards (trade away, discard)
  build A city            A builds road/settlement/city/dev_card (pays cost)
  size A 5                A's public hand size is 5
  steal A B               A steals a random card from B (you don't see which)
  stealme A ore           A steals ore from you / you steal ore from A (use 'lose A ore' for you stealing)
  vibe A has ore 2.5      subjective tell: likelihood ratio 2.5 that A has ore (use <1 for 'seems not to')
  vibe A can city 3       tell that A can afford a city
  hand A                  show belief about A's hand
  can A city              P(A can afford a city)
  has A ore 2             P(A holds >= 2 ore)
  dev buy A | dev mine knight | dev play A knight | dev                dev deck
  seven 9 [players]       odds of surviving 7s until your next turn with a 9-card hand
  roll 6 8                odds for numbers: per roll, within 5 rolls, 7-race
  help | quit"""


def show(name, hb):
    e = hb.expected_hand()
    print(f"  {name}: expected " + ", ".join(f"{r} {e[r]:.2f}" for r in RESOURCES))
    print("  top hands:", [(dict(zip(RESOURCES, h)), round(p, 3)) for h, p in hb.b.top(3)])


def parse_cards(tokens):
    out = {}
    for i in range(0, len(tokens), 2):
        out[tokens[i]] = int(tokens[i + 1])
    return out


def run():
    players: dict[str, HandBelief] = {}
    deck = DevDeck()
    print("Catan Companion demo. Type 'help'.")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); return
        if not line:
            continue
        t = shlex.split(line)
        c, a = t[0], t[1:]
        try:
            if c in ("quit", "exit"): return
            elif c == "help": print(HELP)
            elif c == "players":
                players = {n: HandBelief() for n in a}; print("players:", list(players))
            elif c == "gain": players[a[0]].gain(parse_cards(a[1:])); show(a[0], players[a[0]])
            elif c == "lose": players[a[0]].spend(parse_cards(a[1:])); show(a[0], players[a[0]])
            elif c == "build":
                players[a[0]].build(a[1])
                if a[1] == "dev_card": deck.draw_other(a[0])
                show(a[0], players[a[0]])
            elif c == "size": players[a[0]].observe_hand_size(int(a[1])); show(a[0], players[a[0]])
            elif c == "steal":
                players[a[1]].unknown_steal_out(); players[a[0]].unknown_gain(1)
                show(a[0], players[a[0]]); show(a[1], players[a[1]])
            elif c == "stealme": players[a[0]].unknown_gain(1, {a[1]: 1e-9 + 1}) if False else players[a[0]].gain({a[1]: 1}); show(a[0], players[a[0]])
            elif c == "vibe":
                strength = float(a[3]) if len(a) > 3 else 2.0
                if a[1] == "has": players[a[0]].observe_vibe("has", strength, resource=a[2])
                elif a[1] == "can": players[a[0]].observe_vibe("can_afford", strength, item=a[2])
                else: raise ValueError("vibe A has <resource> [ratio] | vibe A can <item> [ratio]")
                show(a[0], players[a[0]])
            elif c == "hand": show(a[0], players[a[0]])
            elif c == "can": print(f"  P({a[0]} can afford {a[1]}) = {players[a[0]].prob_can_afford(a[1]):.3f}")
            elif c == "has":
                n = int(a[2]) if len(a) > 2 else 1
                print(f"  P({a[0]} has >= {n} {a[1]}) = {players[a[0]].prob_has(a[1], n):.3f}")
            elif c == "dev":
                if a and a[0] == "buy": deck.draw_other(a[1])
                elif a and a[0] == "mine": deck.draw_own(a[1])
                elif a and a[0] == "play": deck.reveal(a[1], a[2])
                u = deck.unseen()
                print("  unseen:", dict(u), "| in deck:", deck.deck_remaining, "| hidden in hands:", dict(deck.held))
                print("  next draw:", {k: round(v, 3) for k, v in deck.next_draw_probs().items()})
            elif c == "seven":
                r = P.seven_report(int(a[0]), int(a[1]) if len(a) > 1 else 4)
                print(f"  {r['rolls']} rolls: P(no 7) {r['p_no_seven']:.3f} | P(forced discard) {r['p_forced_discard']:.3f} | "
                      f"lose {r['cards_lost_if_one_seven']} if one 7 | expected lost {r['expected_cards_lost']:.2f}")
            elif c == "roll":
                nums = [int(x) for x in a]
                print(f"  cards/roll {P.hex_production_per_roll(nums):.3f} | hit in 5 rolls {P.prob_number_hit_within(nums, 5):.3f} | "
                      f"avg wait {P.expected_rolls_until(nums):.1f} rolls")
                for n in nums: print(f"  {n} before a 7: {P.prob_seven_before(n):.3f}")
            else: print("unknown command; try 'help'")
        except (KeyError, IndexError, ValueError) as e:
            print("  error:", e)
