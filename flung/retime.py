"""Change the FLUNG denoising grid without fitting or transferring new projections."""

import argparse
import hashlib
from pathlib import Path
import shutil
import struct


GRIDS = (16, 32, 64)


def tables(root, steps, output):
    """Compute modulation vectors for a new schedule from the original checkpoint."""
    from convert import D, L, SHA, condition, safe_open, torch, write

    path = root / 'model.safetensors'
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != SHA:
            raise ValueError('Expected the FLUNG 8B checkpoint at 38e2406')
    with safe_open(path, framework='pt') as model, torch.inference_mode():
        def get(name):
            return model.get_tensor(name).cuda()

        cond = condition(get, steps)
        output.write(struct.pack('<8sII', b'FLUNGT1', steps, D))
        for layer in range(L):
            for i in (1, 2):
                weight = get(f'blocks.{layer}.mod{i}.lin.weight')
                write(output, torch.nn.functional.linear(cond, weight))


def replace(model, schedule, output):
    """Copy the packed weights with new modulation tables. Only needs the standard library."""
    d, m, v, layers = 3584, 9600, 151936, 34
    magic, old, planes = struct.unpack('<8sII', model.read(16))
    tag, steps, width = struct.unpack('<8sII', schedule.read(16))
    if tag != b'FLUNGT1\0' or steps not in GRIDS or width != d:
        raise ValueError('Invalid modulation table')
    if magic == b'FLUNG04\0' and planes == 1:
        stride = 12
    elif magic == b'FLUNG01\0' and planes in (1, 2):
        stride = 6 * planes
    else:
        raise ValueError('Invalid FLUNG model')
    if old not in GRIDS:
        raise ValueError('Invalid original grid')
    output.write(struct.pack('<8sII', magic, steps, planes))
    size = 256 + (4*d + 3*m)*d//16*stride
    for _ in range(layers):
        model.seek(12*d*(old+1), 1)
        block = schedule.read(12*d*(steps+1))
        weights = model.read(size)
        if len(block) != 12*d*(steps+1) or len(weights) != size:
            raise ValueError('Incomplete layer')
        output.write(block)
        output.write(weights)
    start = output.tell()
    shutil.copyfileobj(model, output, 8 << 20)
    if schedule.read(1) or output.tell() - start != 2*(2*d*d + d + 2*v*d + v):
        raise ValueError('Incorrect file size')


def main():
    """Write new tables with --steps, or install existing ones with --tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='checkpoint directory or converted model')
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--steps', type=int, choices=GRIDS)
    mode.add_argument('--tables', type=Path)
    args = parser.parse_args()
    temp = args.output.with_name(args.output.name + '.partial')
    with temp.open('xb') as output:
        if args.steps:
            tables(args.source, args.steps, output)
        else:
            with args.source.open('rb') as model, args.tables.open('rb') as schedule:
                replace(model, schedule, output)
    temp.rename(args.output)


if __name__ == '__main__':
    main()
