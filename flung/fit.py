"""Fit scaled ternary groups to a linear layer and pack them for gfx1101."""

import torch


GROUP = 16


def closest(w):
    """Return the least-squares trits and scale for every group along the last axis."""
    # With m nonzeros, take the m largest magnitudes and preserve their signs.
    # The reduction in squared error is their squared sum divided by m.
    a = w.abs().sort(descending=True).values
    count = torch.arange(1, w.shape[-1] + 1, device=w.device)
    sums = a.cumsum(-1)
    best = (sums.square() / count).argmax(-1, keepdim=True)
    scale = sums.gather(-1, best) / (best + 1)
    return w.sign() * (w.abs() > 0.5 * scale), scale


def gram(x, damping):
    """Return the damped input second moment for a projection."""
    x = x.flatten(0, -2).float()
    h = x.T @ x / x.shape[0]
    h /= h.diag().mean().clamp_min(1e-20)
    h.diagonal().add_(damping)
    return h


def refine(w, q, scale, h, iterations):
    """Fit all scales for each output jointly by preconditioned conjugate gradients."""
    # For trits Q and group scales s, minimize ||X (W - Qs)^T||^2
    # plus a ridge penalty on the weight residual. Never form per-row systems.
    def apply_h(v):
        return ((v.flatten(1) @ h).view_as(q) * q).sum(-1, keepdim=True)

    def dot(u, v):
        return (u * v).sum(1, keepdim=True)

    inv = (q.square() * h.diagonal().reshape(1, -1, q.size(-1))).sum(-1, keepdim=True)
    inv = inv.clamp_min(1e-8).reciprocal()
    r = apply_h(w - q * scale)
    p = r * inv
    norm = dot(r, p)
    for _ in range(iterations):
        hp = apply_h(q * p)
        alpha = norm / dot(p, hp).clamp_min(1e-30)
        scale = scale + alpha * p
        r = r - alpha * hp
        z = inv * r
        new = dot(r, z)
        p = z + (new / norm.clamp_min(1e-30)) * p
        norm = new
    return scale


def pack(q, scale):
    """Return K-major words and half scales. Bits i and i+16 start adjacent trits."""
    q = (q.int() + 1).reshape(len(q), -1, 8, 2)
    shift = 2 * torch.arange(8, device=q.device)[:, None] + torch.tensor([0, 16], device=q.device)
    words = (q << shift).sum((-1, -2), dtype=torch.int32)
    scales = scale.reshape(len(q), q.size(1), -1).transpose(0, 1)
    return words.T.contiguous(), scales.half().contiguous()


def quantize(weight, x, iterations=12, damping=0.1, planes=1, group=GROUP):
    """Return a reconstructed matrix, the packed planes and the initial ternary fit."""
    h = gram(x, damping) if iterations else None
    restored = torch.zeros_like(weight, dtype=torch.float16)
    initial = torch.empty_like(restored)
    packed = []
    for plane in range(planes):
        codes, scales = [], []
        for start in range(0, len(weight), 1024):
            rows = slice(start, start + 1024)
            w = (weight[rows].float() - restored[rows].float()).reshape(-1, weight.shape[1] // group, group)
            q, scale = closest(w)
            if not plane:
                initial[rows] = (q * scale).flatten(1)
            if iterations:
                scale = refine(w, q, scale, h, iterations)
            code, s = pack(q, scale)
            codes.append(code)
            scales.append(s)
            restored[rows] += (q.half() * scale.half()).flatten(1)
        packed.extend((torch.cat(codes, 1), torch.cat(scales, 1)))
    return restored, packed, initial


def check():
    """Compare the fit with exhaustive enumeration and check the GPU word layout."""
    torch.manual_seed(71)
    w = torch.randn(19, 6)
    q, s = closest(w)
    codes = torch.cartesian_prod(*[torch.tensor([-1., 0., 1.])] * 6)
    gain = (w @ codes.T).square() / codes.square().sum(1).clamp_min(1)
    torch.testing.assert_close((w - q * s).square().sum(1), w.square().sum(1) - gain.max(1).values)
    w = torch.randn(192, 256)
    x = torch.randn(1200, 17) @ torch.randn(17, 256)
    for planes, group in [(1, 16), (2, 16), (1, 4)]:
        out, data, naive = quantize(w, x, planes=planes, group=group)
        assert (x @ (out - w).T).norm() < (x @ (naive - w).T).norm()
        restored = torch.zeros_like(out)
        for word, scale in zip(data[::2], data[1::2]):
            values = [((word.T >> (i // 2 * 2 + i % 2 * 16)) & 3) - 1 for i in range(GROUP)]
            trits = torch.stack(values, -1)
            assert trits.abs().max() == 1
            restored += (trits.view(len(w), -1, group) * scale.transpose(0, 1).reshape(len(w), -1, 1)).flatten(1)
        assert torch.equal(out, restored)
    print('Exhaustive fit, calibration and packed round trip passed.')


if __name__ == '__main__':
    check()