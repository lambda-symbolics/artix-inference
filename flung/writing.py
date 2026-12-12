"""Compare FLUNG replies to the same requests with and without a worked example."""

import argparse
import re
import sys
from collections import Counter

from tokenizers import Tokenizer

from cli import conversation


STORY = (
    'Write a 120-word story in which a sailor hears a bell, a dog leads her to a cave '
    'and she saves a goat. End with the goat eating her hat.',
    'Jo heard a little bell over the sound of the surf. She put down her coil of rope. '
    'There it was again.\n\n'
    'A wet dog stood on the jetty and barked. When Jo took a step towards him, '
    'he trotted down the beach. She followed him to a cave.\n\n'
    'A goat stood on a ledge above the rising water. A brass bell hung round his neck. '
    'Jo waded in up to her waist and took him under one arm.\n\n'
    'Back on the sand, she lay down to catch her breath. The dog licked her face. '
    'Jo reached for her straw hat to keep the sun out of her eyes. The goat was eating it.')

NEWS = (
    'Write a short news story from these notes. Include all the figures and the reason '
    'for the delay. Use continuous prose. Do not invent details.\n'
    'Rain delayed the hill race from April 2 to April 5. There were 49 entrants. '
    'Only 38 finished. The winner was Bea Park. Her time was 71 minutes.',
    'Bea Park won the hill race in 71 minutes on April 5. Rain had delayed the race '
    'by three days from April 2. Of the 49 runners who entered, 38 finished.')

TABLE = (
    'In one sentence, what changed and by how much? Give the percentages for each row.\n'
    '| Route | Old fare | New fare | Decrease |\n|---|---|---|---|\n'
    '| North | 10 | 9 | 10% |\n| South | 25 | 24 | 4% |',
    'Fares fell by 10% on the north route and by 4% on the south route.')


def tasks():
    """Pair each request with a demonstration on a different subject."""
    yield 'bakery', STORY, (
        'Write a 120-word story in which a baker loses a key, a magpie hides it and a child '
        'finds it. End with the child opening the bakery.')
    yield 'tram', STORY, (
        'Write a 120-word story in which the last tram breaks down, a passenger starts '
        'a song and the driver joins in. End with the passengers walking home together.')
    yield 'library', NEWS, (
        'Write a short news story from these notes. Include all the figures and the reason for the move. '
        'Use continuous prose. Do not invent details.\n'
        'Oak Street Library closed on March 14 for roof repairs. On March 18 the librarians moved '
        '3,750 books to the town hall. They opened a temporary reading room there on March 22. '
        'The room has 24 seats. Visitors borrowed 682 books in the first week. '
        'The original building will reopen on July 9.')
    yield 'ferry', NEWS, (
        'Turn these notes into a short newspaper article. Include all the numbers. '
        'Use only these facts.\nFlooding closed Reed Bridge on May 8. Two ferries started '
        'on May 10. Each can carry 18 people. They carried 312 people on the first day. '
        'Reopening was planned for May 30 but has been postponed. No new date is set.')
    yield 'pool', TABLE, (
        'In one sentence, what changed and by how much? Give the percentages for each row.\n'
        '| Layers | Pooled keys per layer | Strided (µs/layer) | Contiguous (µs/layer) | Time reduction |\n'
        '|---|---|---|---|---|\n| 1 | 43,008 | 154.720 | 137.480 | 11.1% |\n'
        '| 16 | 43,008 | 90.692 | 78.010 | 14.0% |')
    yield 'rooms', TABLE, (
        'Summarize the changes in one sentence. Include the percentages for both locations.\n'
        '| Room | Monday visitors | Tuesday visitors | Change |\n|---|---|---|---|\n'
        '| Atrium | 200 | 180 | -10% |\n| Gallery | 50 | 53 | +6% |')


STRUCTURE = (' Use four paragraphs of three sentences each. Give the characters names. '
             'Include dialogue and describe what they see and hear.')


def follow_up():
    """Use four stories and two sets of news notes in list form."""
    for task in tasks():
        if task[1] == STORY:
            yield task
    yield 'kite', STORY, (
        'Write a 120-word story in which a girl builds a kite, the string snaps and a farmer '
        'catches it. End with the girl teaching the farmer to fly it.')
    yield 'clock', STORY, (
        'Write a 120-word story in which a boy fixes a clock, it strikes thirteen and his sister '
        'discovers why. End with the siblings laughing.')
    yield 'rail', NEWS, (
        'Write a newspaper brief from these notes. Include all the figures. Use only these facts.\n'
        '- East Line: service suspended June 6 due to a landslide\n'
        '- June 7: 4 replacement buses, 36 seats each\n'
        '- June 9: west track open, east track still closed\n- No date for full service')
    yield 'sale', NEWS, (
        'Turn these notes into a paragraph for the local paper. Include every figure. Do not invent details.\n'
        '- Brook School book sale: November 2\n- 215 books sold, 37 left over\n'
        '- Raised $860 for a new piano\n- Goal: $1,200\n- Next sale: November 23')


def requests(tokenizer, second=False):
    """Alternate the order of the two prompts across tasks and seeds."""
    for i, (name, example, request) in enumerate(follow_up() if second else tasks()):
        if second and example == STORY:
            variant = conversation([], request + STRUCTURE)
        else:
            variant = conversation([example], request)
        prompts = [tokenizer.encode(t, add_special_tokens=False).ids
                   for t in (conversation([], request), variant)]
        if i == 0:
            yield 'warmup', 400, 0, prompts[0]
        for j, seed in enumerate((1973, 100, 200)):
            for k in range(2):
                changed = (i + j + k) % 2
                yield name, seed, changed, prompts[changed]


def score(tokenizer, log, show, second):
    """Measure length, repetition and timing. Print selected replies for manual checks."""
    totals = [Counter(), Counter()]
    timings = (dict(pair.split('=') for pair in line.split())
               for line in log if line.startswith('layout='))
    for request, line, timing in zip(requests(tokenizer, second), sys.stdin, timings, strict=True):
        name, seed, changed, prompt = request
        ids = list(map(int, line.split()))
        if len(prompt) != int(timing['prompt']) or len(ids) != int(timing['reply']):
            raise ValueError(f'Length mismatch for {name} at seed {seed}, variant={changed}')
        if name == 'warmup':
            continue
        text = tokenizer.decode(ids, skip_special_tokens=False)
        length = len(text.split())
        if show and name in show:
            print(name, seed, changed, length, text)
        if second and name in ('rail', 'sale'):
            continue
        words = re.findall(r'[^\W\d_]+', text.casefold())
        counts = totals[changed]
        counts.update(tokens=len(ids), decode=float(timing['decode_ms']),
                      prefill=float(timing['prefill_ms']), replies=1, capped=int(len(ids) == 256),
                      doubles=sum(a == b for a, b in zip(words, words[1:])))
        if name in ('bakery', 'tram', 'kite', 'clock'):
            counts.update(stories=1, words=length, error=abs(120 - length),
                          near=int(108 <= length <= 132), four=int(len(text.strip().split('\n\n')) == 4))
    for changed, c in enumerate(totals):
        print('variant', changed, 'replies', c['replies'], 'tokens', c['tokens'],
              'doubles', c['doubles'], 'capped', c['capped'],
              'within 10%', c['near'], 'four paragraphs', c['four'],
              'story words', round(c['words'] / c['stories'], 1),
              'mean absolute error', round(c['error'] / c['stories'], 1),
              'reply/s', round(1000 * c['tokens'] / c['decode'], 2),
              'ms/request', round((c['prefill'] + c['decode']) / c['replies'], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('--score', type=argparse.FileType('r'), metavar='LOG')
    parser.add_argument('--follow-up', action='store_true',
                        help='Measure story structure and inspect news replies to lists of facts')
    parser.add_argument('--block', type=int, choices=[32, 64])
    parser.add_argument('--show', nargs='+', metavar='TASK')
    args = parser.parse_args()
    if args.show and not args.score:
        parser.error('Use --show with --score LOG')
    names = [name for name, _, _ in (follow_up() if args.follow_up else tasks())]
    if args.show and not set(args.show) <= set(names):
        parser.error('Choose tasks from: ' + ', '.join(names))
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if args.score:
        score(tokenizer, args.score, args.show, args.follow_up)
    else:
        field = [f':{args.block}'] if args.block else []
        for _, seed, _, ids in requests(tokenizer, args.follow_up):
            print(1, 256, seed, *field, *ids)


if __name__ == '__main__':
    main()
