"""Encode a single user message or decode FLUNG replies, one per line."""

import argparse
import sys
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('message', nargs='?')
    parser.add_argument('--planes', type=int, choices=[1, 2], default=1)
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1973)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--decode', action='store_true')
    mode.add_argument('--block', type=int, choices=[32, 64],
                      help='Denoise the reply in shorter blocks with dense attention')
    mode.add_argument('--guide', nargs='+', type=Path, metavar='FILE',
                      help='Include all files and use line search for recall')
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if args.decode:
        for line in sys.stdin:
            print(tokenizer.decode(list(map(int, line.split())), skip_special_tokens=False))
        return
    message = args.message if args.message is not None else sys.stdin.read()
    prefix = '<|im_start|>user\n'
    suffix = '<|im_end|>\n<|im_start|>assistant\n'

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    offset = None
    limit = 16384
    if args.guide:
        from passages import FilePrompt

        documents = ((path, path.read_text(encoding='utf-8')) for path in args.guide)
        try:
            files = FilePrompt(documents, tokenizer)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        before, after = encode(prefix), encode(f'\n{message}{suffix}')
        offset = files.offset(message, before, after)
        prompt = before + files.ids + after
        limit = 176128
    else:
        prompt = encode(prefix + message + suffix)
    if not 1 <= args.budget <= limit - len(prompt) or not 0 <= args.seed < 2**32:
        parser.error(f'Use at most {limit} tokens for the prompt and reply, and an unsigned 32-bit seed')
    field = []
    if args.block:
        field.append(f':{args.block}')
    elif offset is not None:
        field.append(f'@{offset}')
    print(args.planes, args.budget, args.seed, *field, *prompt)


if __name__ == '__main__':
    main()