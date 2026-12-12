"""Prepare the timing prompts or measure repetition in the three story replies."""

import argparse
import sys

from tokenizers import Tokenizer


QUESTIONS = [
    'What is the capital of France? Give just the city.',
    'What is 17 + 25? Answer with the number only.',
    'List the first ten positive even numbers.',
    'Explain how a rainbow forms in two sentences.',
    'Napiš dvě věty o Praze.',
    'Blueberries grow on shrubs.\n' * 150,
]
STORY = 'Write a 300 word story about a lost dog finding its way home.'
SEEDS = (1973, 100, 200)


def requests(tokenizer, planes, budgets):
    """Start with a full synthetic block for verify.py. Exclude it from timing."""
    def encode(message):
        text = f'<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n'
        return tokenizer.encode(text, add_special_tokens=False).ids

    warmup = encode(QUESTIONS[0])
    print(planes, budgets[0] if budgets else 128, 1973, *([314] * (128 - len(warmup))), *warmup)
    if budgets:
        for _ in range(3):
            for budget in budgets:
                for question in QUESTIONS[:3]:
                    print(planes, budget, 1973, *encode(question))
        return
    for question in QUESTIONS:
        print(planes, 128, 1973, *encode(question))
    for seed in SEEDS:
        print(planes, 256, seed, *encode(STORY))
    for question in QUESTIONS[:3]:
        print(planes, 32, 1973, *encode(question))


def repetitions(replies):
    """Count distinct four-token sequences before the end of each story."""
    rows = [list(map(int, line.split())) for line in replies]
    if len(rows) not in (10, 13):
        raise ValueError('Expected ten or thirteen replies')
    for seed, row in zip(SEEDS, rows[7:10]):
        grams = [tuple(row[i:i+4]) for i in range(len(row) - 3)]
        print(seed, 'tokens', len(row), 'distinct four-grams', len(set(grams)), 'of', len(grams))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--tokenizer')
    source.add_argument('--repetitions', action='store_true')
    parser.add_argument('--planes', type=int, choices=[1, 2], default=1)
    parser.add_argument('--short', type=int, nargs='+', metavar='BUDGET',
                        help='Repeat the first three questions at each budget, three times')
    args = parser.parse_args()
    if args.short and (args.repetitions or not all(1 <= n <= 128 for n in args.short)):
        parser.error('Use --short with --tokenizer and budgets from 1 to 128')
    if args.repetitions:
        repetitions(sys.stdin)
    else:
        requests(Tokenizer.from_file(args.tokenizer), args.planes, args.short)
