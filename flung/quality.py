"""Compare FLUNG reply block sizes on summaries and short writing tasks."""

import argparse
import re
import subprocess
import sys
from collections import Counter

from tokenizers import Tokenizer


def messages():
    """Use the same report and question as in the decode timings."""
    report = subprocess.check_output(
        ['git', 'show', '50ccedc:results/qwen-paired-attention.md'], encoding='utf-8')
    yield 'report', (report + '\nSummarize this report in 200 words. Explain what worked '
                     'and what did not. Include the measured results.\n')
    yield 'library', (
        'Write a short news story from these notes. Include all the figures and the reason for the move. '
        'Use continuous prose. Do not invent details.\n'
        'Oak Street Library closed on March 14 for roof repairs. On March 18 the librarians moved '
        '3,750 books to the town hall. They opened a temporary reading room there on March 22. '
        'The room has 24 seats. Visitors borrowed 682 books in the first week. '
        'The original building will reopen on July 9.')
    yield 'story', (
        'Write a 120-word story in which a baker loses a key, a magpie hides it and a child '
        'finds it. End with the child opening the bakery.')


def requests(tokenizer):
    """Warm up once, then rotate the block sizes across three seeds."""
    for name, message in messages():
        text = f'<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n'
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if name == 'report':
            yield 'warmup', 400, 128, ids
        sizes = [128, 64, 32]
        for seed in (1973, 100, 200):
            for size in sizes:
                yield name, seed, size, ids
            sizes.append(sizes.pop(0))


def score(tokenizer, log, show):
    """Count repeated words and four-token sequences within each timed reply."""
    totals = {size: Counter() for size in (128, 64, 32)}
    timings = (dict(pair.split('=') for pair in line.split())
               for line in log if line.startswith('layout='))
    for request, line, timing in zip(requests(tokenizer), sys.stdin, timings, strict=True):
        name, seed, size, prompt = request
        ids = list(map(int, line.split()))
        if len(prompt) != int(timing['prompt']) or len(ids) != int(timing['reply']):
            raise ValueError(f'Length mismatch for {name} at seed {seed}, block size {size}')
        if name == 'warmup':
            continue
        text = tokenizer.decode(ids, skip_special_tokens=False)
        words = re.findall(r'[^\W\d_]+', text.casefold())
        doubles = sum(a == b for a, b in zip(words, words[1:]))
        grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
        repeats = len(grams) - len(set(grams))
        totals[size].update(tokens=len(ids), ms=float(timing['decode_ms']),
                            doubles=doubles, words=len(words), repeats=repeats, grams=len(grams),
                            capped=int(len(ids) == 256))
        if name == 'library':
            figures = set(re.findall(r'\b\d+\b', text.replace('3,750', '3750')))
            expected = {'14', '18', '3750', '22', '24', '682', '9'}
            totals[size]['library_all_figures'] += int(expected <= figures)
        elif name == 'story':
            totals[size]['story_words'] += len(text.split())
        if show == name:
            print(seed, size, text)
    for size, counts in totals.items():
        print(size, dict(counts), 'reply/s', round(1000 * counts['tokens'] / counts['ms'], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('--score', type=argparse.FileType('r'), metavar='LOG')
    parser.add_argument('--show', choices=('report', 'library', 'story'))
    args = parser.parse_args()
    if args.show and not args.score:
        parser.error('Use --show with --score LOG')
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if args.score:
        score(tokenizer, args.score, args.show)
    else:
        for _, seed, size, ids in requests(tokenizer):
            field = [] if size == 128 else [f':{size}']
            print(1, 256, seed, *field, *ids)


if __name__ == '__main__':
    main()
