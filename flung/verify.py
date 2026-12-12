"""Check one FLUNG forward pass against PyTorch with the same noise and packed weights."""

import argparse
import struct

import numpy as np
import torch
import torch.nn.functional as F

from convert import D, M, V, L, block


def noise(seed):
    """Use the counter hash and Box-Muller transform from run.hip."""
    def mix(x):
        x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
        x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
        return x ^ (x >> 16)

    raw = mix(np.arange(2*128*D, dtype=np.uint32) + mix(np.array([seed], dtype=np.uint32)))
    u, v = torch.from_numpy(raw.astype(np.float32)).cuda().view(128, D, 2).unbind(-1)
    return (-2 * ((u + 1) / 2**32).log()).sqrt() * (v * (2 * torch.pi / 2**32)).cos()


def first_block(line):
    """Read the first reply block size and denoising settings for a 128-token prompt."""
    fields = line.split()
    planes, budget, seed = map(int, fields[:3])
    tokens = fields[3:]
    width = 128
    if tokens and tokens[0] in (':32', ':64'):
        width = int(tokens.pop(0)[1:])
    temperature = 0.3
    if tokens and tokens[0].startswith('^'):
        temperature = float(tokens.pop(0)[1:])
        if not 0.05 <= temperature <= 1:
            raise ValueError('Use a temperature from 0.05 to 1')
    if len(tokens) != 128 or not 1 <= budget <= 16384 - 128:
        raise ValueError('Use 128 prompt tokens and a reply budget from 1 to 16256')
    return planes, min(width, budget), seed, temperature, list(map(int, tokens))


def expected_hint(logits, table, temperature):
    """Compute the expected embedding over the smallest set of tokens at 90% mass."""
    prob = (logits.float() / temperature).softmax(-1)
    p, ids = prob.sort(descending=True, stable=True)
    p = torch.where(p.cumsum(1) - p < .9, p, 0.)
    prob.scatter_(1, ids, p / p.sum(1, keepdim=True))
    return prob @ table.float()


@torch.inference_mode()
def verify(args):
    """Run a full clean block and the first denoising step in one masked pass."""
    with open(args.request) as f:
        planes, budget, seed, temperature, ids = first_block(f.readline())
    src = open(args.model, 'rb')
    magic, steps, stored = struct.unpack('<8sII', src.read(16))
    scales = 4 if magic == b'FLUNG04\0' else 1
    if magic not in (b'FLUNG01\0', b'FLUNG04\0') or not 1 <= planes <= stored:
        raise ValueError('Wrong model header or plane count')

    def read(*shape, dtype=np.float16):
        a = np.fromfile(src, dtype=dtype, count=np.prod(shape)).reshape(shape)
        return torch.from_numpy(a).cuda()

    def matrix(n, k):
        w = torch.zeros(n, k, device='cuda', dtype=torch.half)
        shifts = torch.arange(8, device='cuda')[:, None]*2 + torch.tensor([0, 16], device='cuda')
        for i in range(stored):
            bits = read(k//16, n, dtype=np.int32).T
            scale = read(k//16, n, scales).transpose(0, 1)
            if i < planes:
                trit = ((bits[:, :, None].long() >> shifts.flatten()) & 3).half() - 1
                w += (trit * scale.repeat_interleave(16 // scales, dim=2)).flatten(1)
        return w

    src.seek(-(2*D*D + D + 2*V*D + V)*2, 2)
    input_w, input_b = read(D, 2*D), read(D)
    output = src.tell()
    src.seek(-V*D*2, 2)
    table = read(V, D)
    clean = table[ids]
    h = torch.cat([clean, torch.zeros_like(clean[:budget])])
    state = torch.cat([clean, noise(seed)[:budget].half()])
    x = F.linear(torch.cat([state, h], 1), input_w, input_b)[None]
    index = torch.tensor([[0, 1]], device='cuda')
    if budget < 128:
        index = index.repeat_interleave(128, dim=1)[:, :128+budget]
    src.seek(16)
    for layer in range(L):
        mods = [read(steps+1, 3, D) for _ in range(2)]
        norm = read(2, 64)
        maxima = []

        def project(j, activation):
            n, k = [(3*D, D), (D, D), (2*M, D), (D, M)][j]
            w = matrix(n, k)
            y = F.linear(activation.float(), w.float())
            maxima.extend([activation.abs().max().item(), y.abs().max().item()])
            return y.half() if args.half else y

        x = block(x, index, mods, norm, project)
        print(layer, 'maxima:', *[round(v, 4) for v in maxima], 'state', x.abs().max().item())
        if not x.isfinite().all():
            raise FloatingPointError(layer)
    assert src.tell() == output - (2*D*D + D)*2
    src.seek(output)
    x = F.layer_norm(F.layer_norm(x[0, 128:], (D,), eps=1e-6), (D,), eps=1e-6)
    logits = F.linear(x.half(), read(V, D)) + read(V)
    src.close()
    if args.trace:
        trace = torch.from_numpy(np.fromfile(args.trace, dtype=np.float16)).cuda()
        other = trace[:budget*V].view_as(logits)
        ref = logits.float()
        print('relative error', ((other - ref).norm()/ref.norm()).item(),
              'agreement', (other.argmax(1) == ref.argmax(1)).float().mean().item())
        assert (other - ref).norm() < .01 * ref.norm()
        if trace.numel() > budget*V:
            hint = expected_hint(other, table, temperature)
            actual = trace[budget*V:].view_as(hint).float()
            print('sampler relative error', ((actual - hint).norm()/hint.norm()).item())
            torch.testing.assert_close(actual, hint, rtol=.002, atol=.0001)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('request')
    parser.add_argument('--trace')
    parser.add_argument('--half', action='store_true')
    verify(parser.parse_args())