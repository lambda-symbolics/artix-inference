"""Shorten FLUNG requests by lexical overlap or by truncation."""

import argparse
import math
import sys
import time
from collections import Counter


BLOCK = 128


def select(ids, truncate):
    """Return up to eight blocks in source order. Keep the start and the last two blocks."""
    if len(ids) <= 8 * BLOCK:
        return ids
    first = len(ids) % BLOCK or BLOCK
    middle = [ids[i:i+BLOCK] for i in range(first, len(ids)-2*BLOCK, BLOCK)]
    if truncate:
        chosen = middle[-5:]
    else:
        query = set(ids[-20:])
        matches = [query.intersection(block) for block in middle]
        counts = Counter(token for overlap in matches for token in overlap)
        weights = {token: math.log((len(middle)+1) / count) for token, count in counts.items()}
        scores = [sum(weights[t] for t in overlap) for overlap in matches]
        best = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:5]
        chosen = [middle[i] for i in sorted(best)]
    return ids[:first] + [token for block in chosen for token in block] + ids[-2*BLOCK:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truncate', action='store_true', help='Keep the most recent blocks instead')
    args = parser.parse_args()
    for line in sys.stdin:
        planes, budget, seed, *ids = map(int, line.split())
        start = time.perf_counter()
        selected = select(ids, args.truncate)
        ms = 1000 * (time.perf_counter() - start)
        print(f'source={len(ids)} prompt={len(selected)} select_ms={ms:.2f}', file=sys.stderr)
        print(planes, budget, seed, *selected)


if __name__ == '__main__':
    main()
