"""Prepare FLUNG requests or score recall of lantern colors in a log."""

import argparse
import random
import sys
from collections import Counter

from tokenizers import Tokenizer


COLORS = ('purple', 'orange', 'green', 'yellow', 'pink', 'blue')


def observations(rng, decoys):
    """Yield synthetic weather reports in the order of the observations."""
    places = ('pier', 'farm', 'mill', 'gate', 'cabin', 'lake', 'bridge', 'hill')
    weather = ('mist', 'light rain', 'snow', 'sunshine', 'strong winds', 'fog')
    for day in range(1, 100000):
        place = rng.choice(places)
        state = rng.choice(weather)
        yield f'Day {day}: We saw {state} at the {place} at {rng.randrange(1, 13)} pm.\n'
        if decoys and day % 17 == 0:
            shade = rng.choice(('red', 'white', 'brown', 'black'))
            yield f'The lantern in the {place} is {shade}.\n' if day % 2 else (
                f'The flag in the tower is {shade}.\n')


def cases(tokenizer, lengths, rotation, decoys, paired=False):
    """Yield the length, position or place, color and token IDs for each request."""
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def ask(place):
        return encode(f'\nWhat color is the lantern in the {place}? Answer in one word.'
                      '<|im_end|>\n<|im_start|>assistant\n')

    prefix = encode('<|im_start|>user\n')
    question = ask('tower')
    reports = []
    breaks = [0]
    for line in observations(random.Random(1973), decoys):
        reports.extend(encode(line))
        breaks.append(len(reports))
        if len(reports) >= max(lengths):
            break
    for length in lengths:
        if paired:
            places = ('tower', 'barn')
            colors = [COLORS[(rotation+i) % len(COLORS)] for i in range(2)]
            facts = [f'The lantern in the {p} is {c}.\n' for p, c in zip(places, colors)]
            left, right = map(encode, facts)
            n = length - len(prefix) - len(left) - len(right) - len(question)
            a, b = [min(breaks, key=lambda i: abs(i - k*n//3)) for k in (1, 2)]
            if not 0 < a < b < n:
                raise ValueError('The prompt is too short for two facts')
            log = prefix + reports[:a] + left + reports[a:b] + right + reports[b:n-1] + encode('\n')
            for place, color in zip(places, colors):
                ids = log + ask(place)
                text = tokenizer.decode(ids, skip_special_tokens=False)
                if len(ids) != length or any(text.count(fact) != 1 for fact in facts):
                    raise ValueError('Invalid paired prompt')
                yield length, place, color, ids
            continue
        for index, depth in enumerate(('first', 'middle', 'last')):
            color = COLORS[(index + rotation) % len(COLORS)]
            fact = f'The lantern in the tower is {color}.\n'
            note = encode(fact)
            n = length - len(prefix) - len(note) - len(question)
            if n < 1:
                raise ValueError('The prompt is too short for the question and fact')
            filler = reports[:n-1] + encode('\n')
            cut = min(breaks, key=lambda i: abs(i - n // 2))
            before = (0, cut, n)[index]
            body = filler[:before] + note + filler[before:]
            ids = prefix + body + question
            text = tokenizer.decode(ids, skip_special_tokens=False)
            if len(ids) != length or text.count(color) != 1 or fact not in text:
                raise ValueError('Invalid retrieval prompt')
            yield length, depth, color, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('length', nargs='+', type=int)
    parser.add_argument('--rotation', type=int, default=0)
    parser.add_argument('--decoys', action='store_true', help='Add other lanterns and flags')
    parser.add_argument('--paired', action='store_true', help='Ask about two lanterns in the same log')
    parser.add_argument('--score', action='store_true', help='Read reply IDs from standard input')
    args = parser.parse_args()
    minimum = 128 if args.paired else 64
    if min(args.length) < minimum or max(args.length) > 172016:
        parser.error(f'Use prompt lengths from {minimum} to 172016')
    tokenizer = Tokenizer.from_file(args.tokenizer)
    requests = cases(tokenizer, args.length, args.rotation, args.decoys, args.paired)
    if not args.score:
        for _, _, _, ids in requests:
            print(1, 128, 1973, *ids)
        return
    print('length depth expected exact present tokens most_repeated')
    for (length, depth, color, _), line in zip(requests, sys.stdin, strict=True):
        ids = list(map(int, line.split()))
        reply = tokenizer.decode(ids, skip_special_tokens=False).strip().lower()
        exact = reply.rstrip('.!') == color
        words = [w.strip('.,!?:"\'') for w in reply.split()]
        print(length, depth, color, int(exact), int(color in words), len(ids),
              max(Counter(ids).values(), default=0))


if __name__ == '__main__':
    main()
