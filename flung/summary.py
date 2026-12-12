"""Summarize percentage changes in a Markdown report, one section at a time."""

import argparse
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer


PERCENT = re.compile(r'(?<![\w.])(\d+(?:\.\d+)?)\s*%')
BUDGET = 128


def sections(text):
    """Keep the paragraphs with percentages under each Markdown heading."""
    parts = re.split(r'(?m)^#{1,6}[ \t]+([^\n]+)$', text)
    headings = ['Results', *parts[1::2]]
    for heading, body in zip(headings, parts[::2], strict=True):
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', body) if PERCENT.search(p)]
        if paragraphs:
            yield heading.strip(), '\n\n'.join(paragraphs)


def message(heading, passage):
    """Ask for a sentence about the changes in one section."""
    return (f'{heading}\n\n{passage}\n\n'
            'In one sentence, what changed and by how much? '
            'Include the exact percentages and say what each one measures.')


def display(tokenizer, groups, lines):
    """Print the replies and flag differences from the source percentages."""
    for (heading, passage), line in zip(groups, lines, strict=True):
        ids = list(map(int, line.split()))
        reply = tokenizer.decode(ids, skip_special_tokens=False)
        print(f'## {heading}\n\n{reply}\n')
        source = set(PERCENT.findall(passage))
        generated = set(PERCENT.findall(reply))
        differences = [('Source only', source - generated), ('Reply only', generated - source)]
        for label, values in differences:
            if values:
                numbers = ', '.join(n + '%' for n in sorted(values))
                print(f'{heading}: {label}: {numbers}', file=sys.stderr)
        if len(ids) == BUDGET:
            print(f'{heading}: Reply reached {BUDGET} tokens', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('report', type=Path)
    parser.add_argument('--seed', type=int, default=1973)
    parser.add_argument('--decode', action='store_true')
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    try:
        groups = list(sections(args.report.read_text(encoding='utf-8')))
    except (OSError, UnicodeError) as error:
        parser.error(str(error))
    if not groups:
        parser.error('No percentages in the report')
    if not 0 <= args.seed < 2**32:
        parser.error('Use an unsigned 32-bit seed')
    if args.decode:
        try:
            display(tokenizer, groups, sys.stdin)
        except (ValueError, OverflowError) as error:
            parser.error(f'Expected one line of token IDs per section: {error}')
        return
    requests = []
    for heading, passage in groups:
        prompt = f'<|im_start|>user\n{message(heading, passage)}<|im_end|>\n<|im_start|>assistant\n'
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) + BUDGET > 16384:
            parser.error(f'Section too long: {heading}')
        requests.append(ids)
    for ids in requests:
        print(1, BUDGET, args.seed, *ids)


if __name__ == '__main__':
    main()
