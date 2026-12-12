"""Encode a single user message or decode FLUNG replies, one per line."""

import argparse
import sys

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('message', nargs='?')
    parser.add_argument('--planes', type=int, choices=[1, 2], default=1)
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1973)
    parser.add_argument('--decode', action='store_true')
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if args.decode:
        for line in sys.stdin:
            print(tokenizer.decode(list(map(int, line.split())), skip_special_tokens=False))
        return
    message = args.message if args.message is not None else sys.stdin.read()
    text = f'<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n'
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    if not 1 <= args.budget <= 16384 - len(prompt) or not 0 <= args.seed < 2**32:
        parser.error('Use at most 16384 tokens for the prompt and reply, and an unsigned 32-bit seed')
    print(args.planes, args.budget, args.seed, *prompt)


if __name__ == '__main__':
    main()