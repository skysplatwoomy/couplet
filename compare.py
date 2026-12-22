"""Give the same opening to both trained poetry models on CPU."""
import argparse
import secrets

from duel.pair import Pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opening",nargs="?",default="The first snow")
    parser.add_argument("--seed",type=int,help="Unsigned 32-bit seed, random by default")
    parser.add_argument("--lines",type=int,choices=(4,8),default=4)
    parser.add_argument("--warmth",type=float,default=1.0,help="Temperature multiplier, 0.6 to 1.4")
    args = parser.parse_args()
    seed = secrets.randbits(32) if args.seed is None else args.seed
    try:
        replies = Pair().reply(args.opening, seed, lines=args.lines, warmth=args.warmth)["replies"]
    except (ValueError,RuntimeError) as error:
        parser.error(str(error))
    print("Seed",seed)
    for model,credit in (("river","River by GPT 6.3 Astra"),("poet","Poet by Claude Opus 5.6")):
        print(f"\n{credit}\n{'─'*len(credit)}\n{replies[model]}")


if __name__ == "__main__":
    main()
