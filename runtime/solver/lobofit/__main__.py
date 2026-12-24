import argparse
import json
import sys

from .ffxiv import from_spec


def main():
    parser = argparse.ArgumentParser(description="Evaluate LoBoFit on a RavaFit specification")
    parser.add_argument("spec")
    args = parser.parse_args()
    result = from_spec(args.spec, lambda *row: print(*row, file=sys.stderr, flush=True))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
