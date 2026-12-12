"""Compare denoising temperatures on matched stories and news briefs."""

import argparse
import re
import sys
from collections import Counter

from tokenizers import Tokenizer

from cli import conversation, temperature
from writing import STORY, STRUCTURE, follow_up


def subjects(fresh):
    """Return the topic, the story flag and the user message for each subject."""
    if not fresh:
        for name, example, request in follow_up():
            yield name, example == STORY, request
        return
    yield 'ring', True, (
        'Write a 120-word story in which a cook drops a ring into a pie and a waiter finds it. '
        'End with the waiter returning the ring to the cook.')
    yield 'tent', True, (
        'Write a 120-word story in which a storm blows away a tent and two hikers take shelter '
        'in a barn. End with a cow wearing the tent.')
    yield 'violin', True, (
        'Write a 120-word story in which a girl hears a violin in the attic and finds her '
        'grandfather playing it. End with him teaching her a tune.')
    yield 'parcel', True, (
        'Write a 120-word story in which a postman delivers a parcel to the wrong house '
        'and a boy takes it next door. End with the boy getting a slice of cake.')
    yield 'market', False, (
        'Write a newspaper brief from these notes. Include all the figures. Use only these facts.\n'
        '- Gale damaged the market roof on May 4\n- May 6: 18 stalls moved to the park\n'
        '- May 12: 7 returned to the hall, 11 still in the park\n- No date for full reopening')
    yield 'swim', False, (
        'Turn these notes into a paragraph for the local paper. Include every figure. Do not invent details.\n'
        '- Lake Club charity swim: August 3\n- 83 swimmers entered, 69 finished\n'
        '- Raised $740 for new boats\n- Goal: $950\n- Next swim: August 17')


def requests(tokenizer, fresh, values):
    """Rotate the order of the temperatures across prompts and seeds."""
    for i, (name, story, message) in enumerate(subjects(fresh)):
        text = conversation([], message + STRUCTURE if story else message)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if i == 0:
            yield 'warmup', story, 400, 0.3, ids
        for j, seed in enumerate((1973, 100, 200)):
            for k in range(len(values)):
                yield name, story, seed, values[(3*i + j + k) % len(values)], ids


def score(tokenizer, rows, args):
    """Print selected replies and report story lengths, paragraph counts and decode speeds."""
    timings = (dict(pair.split('=') for pair in line.split())
               for line in args.score if line.startswith('layout='))
    totals = {value: Counter() for value in args.values}
    for row, reply, timing in zip(rows, sys.stdin, timings, strict=True):
        name, story, seed, value, prompt = row
        ids = list(map(int, reply.split()))
        if len(prompt) != int(timing['prompt']) or len(ids) != int(timing['reply']):
            raise ValueError(f'Length mismatch for {name} at seed {seed} and temperature {value}')
        if name == 'warmup':
            continue
        text = tokenizer.decode(ids, skip_special_tokens=False)
        length = len(text.split())
        if args.show and name in args.show:
            print(name, seed, value, length, text)
        if not story:
            continue
        words = re.findall(r'[^\W\d_]+', text.casefold())
        four = len(text.strip().split('\n\n')) == 4
        near = 108 <= length <= 132
        totals[value].update(stories=1, tokens=len(ids), decode=float(timing['decode_ms']),
                             prefill=float(timing['prefill_ms']), capped=len(ids) == 256,
                             doubles=sum(a == b for a, b in zip(words, words[1:])),
                             words=length, error=abs(120 - length), near=near,
                             four=four, both=four and near)
    for value, c in totals.items():
        print(value, 'stories', c['stories'], 'doubles', c['doubles'], 'capped', c['capped'],
              'near', c['near'], 'four', c['four'], 'both', c['both'],
              'words', round(c['words'] / c['stories'], 1),
              'mean absolute error', round(c['error'] / c['stories'], 1),
              'reply/s', round(1000 * c['tokens'] / c['decode'], 2),
              'ms/story', round((c['prefill'] + c['decode']) / c['stories'], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('values', type=temperature, nargs='+')
    parser.add_argument('--fresh', action='store_true', help='Use six new subjects')
    parser.add_argument('--score', type=argparse.FileType('r'), metavar='LOG')
    parser.add_argument('--show', nargs='+', metavar='TASK')
    args = parser.parse_args()
    if len(set(args.values)) != len(args.values):
        parser.error('Choose distinct temperatures')
    if args.show and not args.score:
        parser.error('Use --show with --score LOG')
    names = [name for name, _, _ in subjects(args.fresh)]
    if args.show and not set(args.show) <= set(names):
        parser.error('Choose tasks from: ' + ', '.join(names))
    tokenizer = Tokenizer.from_file(args.tokenizer)
    rows = requests(tokenizer, args.fresh, args.values)
    if args.score:
        score(tokenizer, rows, args)
    else:
        for _, _, seed, value, ids in rows:
            field = [] if value == 0.3 else [f'^{value}']
            print(1, 256, seed, ':32', *field, *ids)


if __name__ == '__main__':
    main()
