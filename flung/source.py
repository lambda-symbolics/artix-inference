"""Prepare and score FLUNG questions about a fixed checkout of artix-inference."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

from passages import FilePrompt, excerpt


REVISION = '50ccedcbe941a8c5713a560c4e61248a527d4511'
FILES = (
    'bench/cm1-score-layout.cpp',
    'bench/dense-activation-route.cpp',
    'results/compact-decode.md',
    'bench/indexer-wmma.cpp',
    'results/contiguous-pool.md',
    'bench/pool-topk-route.cpp',
    'results/qwen-swift.md',
    'bench/qwen-capture-compact.cpp',
    'results/qwen-paired-attention.md',
    'bench/qwen-routing-overlap.cpp',
    'results/qwen-thinking-budget.md',
    'bench/routed-f16-check.cpp',
    'bench/routed-tail-check.cpp',
    'flung/check.hip',
)

# Use one unambiguous source fragment per question. Parentheses mark the answer.
QUESTIONS = (
    ('dense', 'In dense-activation-route.cpp, what is checked_cols?', 'checked_cols = (29);'),
    ('splits', 'How many splits did compact attention use during single-query decode?',
     'Compact attention used 2,051 row slots, (33) splits'),
    ('indexer', 'In indexer-wmma.cpp, what is repeats?', 'repeats = (15);'),
    ('pool', 'How many MiB did the contiguous keys alone occupy?',
     'contiguous keys alone occupy (89.25) MiB'),
    ('topk', 'In pool-topk-route.cpp, what is repeats?', 'repeats = (21);'),
    ('swift', 'What was the original thinking budget in tokens for Swift?',
     'original thinking budget of (768) tokens'),
    ('capture', 'In qwen-capture-compact.cpp, what is batch_size?', 'batch_size = (896);'),
    ('paired', 'How many measured samples per arm and layer in the paired attention replay?',
     'Each layer and arm contributed (22) measured samples'),
    ('routing', 'In qwen-routing-overlap.cpp, what is batch_size?', 'batch_size = (512);'),
    ('budget', 'How many seconds did cold prefill take in the thinking budget replay?',
     'cold prefill took (104.23) seconds'),
    ('f16', 'In routed-f16-check.cpp, what is checked_rows?', 'tokens = 37, checked_rows = (11);'),
    ('tail', 'In routed-tail-check.cpp, what is n?', 'constexpr int n = (274);'),
)

FOLLOWUP = (
    ('rows', 'How many checked_rows are there in dense-activation-route.cpp?',
     'checked_rows = (32);'),
    ('width', 'What value does indexer-wmma.cpp use for width?', 'int width = (128);'),
    ('median', 'How many samples went into the median for each contiguous pool layout?',
     'median of (31) samples per layout'),
    ('picks', 'What is the value of picks in pool-topk-route.cpp?', 'int picks = (512);'),
    ('size', 'In qwen-capture-compact.cpp, how large is context_size?',
     'context_size = (176128);'),
    ('merge', 'By what percentage did the ordered merge time drop?',
     'The merge took (61.6)% less time'),
    ('experts', 'What is expert_count in qwen-routing-overlap.cpp?', 'expert_count = (256);'),
    ('allocation', 'How many MiB did the Vulkan sidecar allocation for Qwen require?',
     'one (57.28) MiB Vulkan sidecar allocation'),
    ('banks', 'How many banks are there in routed-f16-check.cpp?', 'used = 8, banks = (4);'),
    ('cases', 'How many edge cases did the fixture pass after the ordered merge change?',
     'The two F16 unions returned identical output on the edge cases and all ten captured '
     'layers. The fixture passed (42) edge'),
    ('runs', 'How many runs are there in routed-f16-check.cpp?', 'warmups = 3, runs = (17);'),
    ('layers', 'How many layers use separate buffer ranges for contiguous keys?',
     'The (16) layers use separate buffer ranges'),
)


def checkout(root):
    """Yield the path and text of each file at the pinned revision in ROOT."""
    for path in FILES:
        data = subprocess.check_output(['git', 'show', f'{REVISION}:{path}'], cwd=root)
        yield path, data.decode()


def evidence(text, pattern):
    """Return the source fragment and numeric answer after checking uniqueness."""
    fragment = pattern.replace('(', '').replace(')', '')
    answer = pattern.split('(')[1].split(')')[0]
    if text.count(fragment) != 1:
        raise ValueError(f'Expected one occurrence of {fragment}')
    return fragment, answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--mode', choices=('full', 'oracle', 'closed', 'snippet'), default='full')
    parser.add_argument('--guide', action='store_true', help='Select a recall span by line search')
    parser.add_argument('--followup', action='store_true', help='Use the second set of questions')
    parser.add_argument('--score', action='store_true', help='Read one reply per line')
    parser.add_argument('--log', type=Path, help='Read recall offsets from decoder stderr')
    args = parser.parse_args()
    if args.guide and args.mode != 'full':
        parser.error('Use --guide with --mode full')
    tokenizer = Tokenizer.from_file(args.tokenizer)

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    files = FilePrompt(checkout(args.repo), tokenizer)
    prefix = encode('<|im_start|>user\nAnswer with just the number.\n')
    questions = FOLLOWUP if args.followup else QUESTIONS
    starts = [None] * len(questions)
    if args.log:
        if not args.score or args.mode != 'full':
            parser.error('Use --log with --score and --mode full')
        starts = [int(s) for s in re.findall(r'^recall_start=(-?\d+)', args.log.read_text(), re.M)]
    if args.score:
        print('case tokens expected exact present evidence')
    replies = sys.stdin if args.score else [None] * len(questions)
    for (name, question, pattern), start, reply in zip(questions, starts, replies, strict=True):
        if args.score or args.mode == 'oracle':
            fragment, answer = evidence(files.text, pattern)
        suffix = encode(f'\n{question}<|im_end|>\n<|im_start|>assistant\n')
        ids = files.ids
        offset = files.offset(question, prefix, suffix) if args.guide else None
        if args.mode == 'oracle':
            center = files.body.char_to_token(files.text.index(fragment) + len(fragment)//2)
            ids = ids[center-64:center+64]
            if fragment not in decode(ids):
                raise ValueError(f'Incomplete evidence for {name}')
        elif args.mode == 'closed':
            ids = []
        elif args.mode == 'snippet':
            match = files.index.find(question)
            ids = encode(excerpt(*match)) if match else []
        prompt = prefix + ids + suffix
        if not args.score:
            hint = [] if offset is None else [f'@{offset}']
            print(1, 32, 1973, *hint, *prompt)
            continue
        result = decode(list(map(int, reply.split()))).strip().removesuffix('.')
        present = answer in re.findall(r'\d+(?:\.\d+)?', result)
        hit = '-'
        if args.mode == 'snippet':
            hit = int(fragment in decode(ids))
        if start is not None:
            if offset is not None and start != offset:
                raise ValueError(f'Unexpected recall span for {name}')
            first = (len(prompt) - 1) % 128 + 1
            if start != -1 and not first <= start <= len(prompt) - 896 - 128:
                raise ValueError(f'Invalid offset for {name}')
            hit = int(start >= 0 and fragment in decode(prompt[start:start+128]))
        print(name, len(prompt), answer, int(result == answer), int(present), hit)


if __name__ == '__main__':
    main()
