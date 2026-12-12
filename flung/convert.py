"""Convert the released FLUNG 8B checkpoint one layer at a time with PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from fit import quantize

D, M, V, L = 3584, 9600, 151936, 34
SHA = '44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e'
NAMES = ['attn.qkv', 'attn.proj', 'mlp.0', 'mlp.2']


def grid(steps):
    """Return the clean time and the backtracked time pairs for the linear grid."""
    t = torch.linspace(1., .01, steps + 1)
    a = (1 - 5 * (t[:-1] - t[1:])).clamp(0, 1)
    return F.pad(torch.stack([1 - a * (1 - t[:-1]), t[1:]]), (1, 0))


def condition(get, steps):
    """Evaluate both time embedders once per distinct time pair."""
    def embed(name, t):
        def project(layer, h):
            prefix = name + '.mlp.' + layer
            return F.linear(h, get(prefix + '.weight'), get(prefix + '.bias'))

        phase = t[:, None] * 10000 ** (-torch.arange(128, device=t.device) / 128)
        state = torch.cat([phase.cos(), phase.sin()], -1).bfloat16()
        return project('out_layer', F.silu(project('in_layer', state)))

    t, ref = grid(steps).cuda()
    return F.silu(embed('time_embed', t) + embed('ref_time_embed', ref) * (t != 0)[:, None])


def examples(root, n):
    """Use separate Dolly records for calibration and validation. Split each into two blocks."""
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    rows = []
    with (root / 'dolly.jsonl').open() as source:
        for line in source:
            record = json.loads(line)
            user = (record['instruction'] + '\n' + record['context']).strip()
            text = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{record['response']}<|im_end|>"
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) >= 256:
                rows.append(ids[-256:])
                if len(rows) == n:
                    return torch.tensor(rows, device='cuda')
    raise ValueError('Too few eligible Dolly examples')


def inputs(get, ids, steps):
    """Mix clean prefixes and noisy suffixes at several stages of denoising."""
    n = len(ids)
    clean = F.normalize(get('embed_table.weight')[ids].float(), dim=-1) * 1.2
    idx = (torch.arange(n, device='cuda') % 8 * (steps - 1) / 7).round().long() + 1
    index = torch.stack([torch.zeros_like(idx), idx], 1)
    t = grid(steps)[0].cuda()[index][:, :, None, None]
    clean = clean.view(n, 2, 128, D)
    state = (1 - t) * clean + t * torch.randn_like(clean)
    # The first step has no hint. Later hints contain a mixture of correct,
    # uncertain and incorrect tokens, rather than a copy of the clean target.
    mix = torch.rand(n, 2, 128, 1, device='cuda')
    hint = torch.where(mix >= t, clean, torch.where(mix < .25 * t, clean.roll(1, 2), 0.))
    hint = torch.where(t == 1, 0., hint)
    x = torch.cat([state, hint], -1).reshape(n, 256, D * 2)
    return F.linear(x.bfloat16(), get('self_cond_proj.weight'), get('self_cond_proj.bias')), index


def attention(qkv, norm):
    """Apply QK normalization, adjacent-pair RoPE and block-causal attention."""
    n = qkv.shape[1]
    q, k, v = qkv.reshape(len(qkv), n, 3, 56, 64).permute(2, 0, 3, 1, 4)
    pos = torch.arange(n, device=q.device)
    angle = pos[:, None] * 10000 ** (-torch.arange(32, device=q.device) / 32)
    phase = torch.polar(torch.ones_like(angle), angle)

    def rotate(x, scale):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        pairs = torch.view_as_complex((y.bfloat16() * scale).float().unflatten(-1, (32, 2)))
        return torch.view_as_real(pairs * phase).flatten(-2).to(v.dtype)

    mask = (pos[:, None] // 128 >= pos[None, :] // 128)
    y = F.scaled_dot_product_attention(rotate(q, norm[0]), rotate(k, norm[1]), v, attn_mask=mask)
    return y.transpose(1, 2).reshape(len(qkv), n, D)


def block(x, index, mods, norm, project):
    """Apply one block with a modulation index per 128-token group or per token."""
    for i, mod in enumerate(mods):
        shift, scale, gate = mod[index].unbind(2)
        y = F.layer_norm(x, (D,), eps=1e-6).unflatten(1, (index.size(1), -1))
        y = ((1 + scale.unsqueeze(2)) * y + shift.unsqueeze(2)).flatten(1, 2)
        u = project(2 * i, y)
        if i == 0:
            z = attention(u, norm)
        else:
            a, b = u.chunk(2, -1)
            z = F.silu(a) * b
        update = project(2 * i + 1, z).unflatten(1, (index.size(1), -1))
        x = x + (gate.unsqueeze(2) * update).flatten(1, 2)
    return x


def write(output, tensor):
    """Write packed words or finite FP16 values in contiguous row-major order."""
    if tensor.is_floating_point():
        tensor = tensor.half()
        if not tensor.isfinite().all():
            raise FloatingPointError('Nonfinite parameter after FP16 conversion')
    tensor.contiguous().cpu().numpy().tofile(output)


def score(get, states, ids):
    """Compare the held-out noisy suffixes to the teacher without materializing all logits."""
    weight, bias = get('output_head.proj.weight'), get('output_head.proj.bias')
    totals = torch.zeros(len(states), 3, device='cuda')
    for row in range(len(ids)):
        for i, state in enumerate(states):
            x = F.layer_norm(state[row, 128:], (D,), eps=1e-6)
            x = F.layer_norm(x, (D,), eps=1e-6)
            logits = F.linear(x, weight, bias).float()
            if i == 0:
                teacher = logits.softmax(-1)
            totals[i, 0] += F.cross_entropy(logits, ids[row, 128:])
            totals[i, 1] += (logits.argmax(-1) == teacher.argmax(-1)).float().mean()
            totals[i, 2] += F.kl_div(logits.log_softmax(-1), teacher, reduction='batchmean')
    if not totals.isfinite().all():
        raise FloatingPointError('Nonfinite denoising metrics')
    for name, result in zip(['teacher', 'nearest', 'calibrated', 'residual'], totals / len(ids)):
        print(name, 'CE, teacher agreement, KL:', *result.tolist())


@torch.inference_mode()
def convert(args, model, output):
    """Stream the transformer in layer order and compare the fit on unseen records."""
    def get(name):
        return model.get_tensor(name).cuda()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.monotonic()
    steps = args.steps
    magic = b'FLUNG04\0' if args.group == 4 else b'FLUNG01\0'
    output.write(struct.pack('<8sII', magic, steps, args.planes))
    cond = condition(get, steps)
    ids = examples(args.root, args.samples + args.test)
    x, index = inputs(get, ids, steps)
    held = slice(args.samples, None)
    students = [x[held].clone() for _ in range(1 + args.planes)]
    for layer in range(L):
        prefix = f'blocks.{layer}.'
        mods = [F.linear(cond, get(prefix + f'mod{i}.lin.weight')).view(-1, 3, D) for i in (1, 2)]
        norm = [get(prefix + f'attn.norm.{key}_norm.scale') for key in ('query', 'key')]
        for tensor in mods + norm:
            write(output, tensor)
        fitted = []

        def project(j, activation):
            weight = get(prefix + NAMES[j] + '.weight')
            teacher = F.linear(activation, weight)
            w, data, naive = quantize(weight, activation[:args.samples], args.iterations,
                                      args.damping, group=args.group)
            variants = [naive, w]
            if args.planes == 2:
                correction, extra, _ = quantize(weight.float() - w.float(), activation[:args.samples],
                                                 args.iterations, args.damping)
                data.extend(extra)
                variants.append(w + correction)
            for tensor in data:
                write(output, tensor)
            fitted.append([v.bfloat16() for v in variants])
            return teacher

        x = block(x, index, mods, norm, project)
        for i, state in enumerate(students):
            students[i] = block(state, index[held], mods, norm, lambda j, a: F.linear(a, fitted[j][i]))
        fitted.clear()
        error = [float((v.float() - x[held]).norm() / x[held].float().norm()) for v in students]
        print(f'layer {layer:2d} after {time.monotonic() - start:.1f} s, relative errors:', *error, flush=True)
    score(get, [x[held]] + students, ids[held])
    for key in ['self_cond_proj.weight', 'self_cond_proj.bias', 'output_head.proj.weight', 'output_head.proj.bias']:
        write(output, get(key))
    for chunk in model.get_tensor('embed_table.weight').split(4096):
        write(output, F.normalize(chunk.cuda().float(), dim=-1) * 1.2)


def main():
    """Check the source digest and publish a complete file by atomic rename."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--test', type=int, default=16)
    p.add_argument('--iterations', type=int, default=16)
    p.add_argument('--damping', type=float, default=.1)
    p.add_argument('--steps', type=int, choices=[16, 32, 64], default=32)
    p.add_argument('--planes', type=int, choices=[1, 2], default=1)
    p.add_argument('--group', type=int, choices=[4, 16], default=16)
    p.add_argument('--seed', type=int, default=1973)
    args = p.parse_args()
    if args.group == 4 and args.planes != 1:
        p.error('Group size four requires one plane')
    if min(args.samples, args.test) < 1 or args.iterations < 0 or args.damping <= 0:
        p.error('Invalid fit settings')
    path = args.root / 'model.safetensors'
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != SHA:
            raise ValueError('Expected the FLUNG 8B checkpoint at 38e2406')
    temp = args.output.with_name(args.output.name + '.partial')
    with safe_open(path, framework='pt') as model, temp.open('xb') as output:
        convert(args, model, output)
    temp.rename(args.output)


if __name__ == '__main__':
    main()