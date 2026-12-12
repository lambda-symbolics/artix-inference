"""Encode a user message with optional examples or decode FLUNG replies."""

import argparse
import sys
from pathlib import Path

from tokenizers import Tokenizer


def conversation(examples, message):
    """Format example turns and the final request without an empty thinking block."""
    turns = []
    for question, answer in examples:
        turns.append(f'<|im_start|>user\n{question}<|im_end|>\n')
        turns.append(f'<|im_start|>assistant\n{answer}<|im_end|>\n')
    turns.append(f'<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n')
    return ''.join(turns)


def read_example(path):
    """Read one plain text turn from a file."""
    text = path.read_text(encoding='utf-8').strip()
    if not text or '<|im_start|>' in text or '<|im_end|>' in text:
        raise ValueError(f'Expected a nonempty message without chat markers in {path}')
    return text


def temperature(text):
    """Parse the temperature for the estimate of the clean embedding."""
    value = float(text)
    if not 0.05 <= value <= 1:
        raise argparse.ArgumentTypeError('Use a temperature from 0.05 to 1')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('message', nargs='?')
    parser.add_argument('--planes', type=int, choices=[1, 2], default=1)
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1973)
    parser.add_argument('--temperature', type=temperature,
                        help='Set the temperature for denoising (0.05 to 1, default 0.3)')
    parser.add_argument('--example', nargs=2, type=Path, action='append', default=[],
                        metavar=('QUESTION', 'ANSWER'), help='Prepend a pair of example files')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--decode', action='store_true')
    mode.add_argument('--block', type=int, choices=[32, 64],
                      help='Denoise the reply in shorter blocks with dense attention')
    mode.add_argument('--guide', nargs='+', type=Path, metavar='FILE',
                      help='Include all files and use line search for recall')
    args = parser.parse_args()
    if args.example and (args.guide or args.decode):
        parser.error('Use --example without --guide or --decode')
    if args.temperature is not None and args.decode:
        parser.error('Use --temperature without --decode')
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if args.decode:
        for line in sys.stdin:
            print(tokenizer.decode(list(map(int, line.split())), skip_special_tokens=False))
        return
    message = args.message if args.message is not None else sys.stdin.read()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    offset = None
    limit = 16384
    if args.guide:
        from passages import FilePrompt
        prefix = '<|im_start|>user\n'
        suffix = '<|im_end|>\n<|im_start|>assistant\n'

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
        try:
            examples = [(read_example(q), read_example(a)) for q, a in args.example]
        except (OSError, ValueError) as error:
            parser.error(str(error))
        prompt = encode(conversation(examples, message))
    if not 1 <= args.budget <= limit - len(prompt) or not 0 <= args.seed < 2**32:
        parser.error(f'Use at most {limit} tokens for the prompt and reply, and an unsigned 32-bit seed')
    field = []
    if args.block:
        field.append(f':{args.block}')
    elif offset is not None:
        field.append(f'@{offset}')
    if args.temperature is not None:
        field.append(f'^{args.temperature}')
    print(args.planes, args.budget, args.seed, *field, *prompt)


if __name__ == '__main__':
    main()