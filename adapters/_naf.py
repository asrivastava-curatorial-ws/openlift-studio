"""NAF (Neighborhood Attention Filtering, valeoai/NAF, Apache-2.0): sharpens the features of an image model to pixel
resolution. Used by Pixal3D.

Its attention step normally needs NATTEN, a library that has to be compiled for the exact GPU and PyTorch. Here the
same neighbourhoods are worked out with plain matrix products instead (every fine pixel looks at the 9 × 9 coarse
cells around its own cell, moved inwards at the border), so nothing has to be compiled. Results are the same.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path


def neighbours(n: int, k: int, device):
    """For each of n cells the k cells it sees: centred, shifted inwards at the ends."""
    import torch
    start = (torch.arange(n, device=device) - k // 2).clamp(0, max(0, n - k))
    return start[:, None] + torch.arange(min(k, n), device=device)[None]


def attend(q, k, v, heads: int, kernel: int = 9, rows: int = 4):
    """q [b, c, H, W] fine; k [b, c, h, w] and v [b, e, h, w] coarse, H and W multiples of h and w → [b, e, H, W]."""
    import torch
    b, c, H, W = q.shape
    h, w = k.shape[-2:]
    sy, sx = H // h, W // w
    d, e = c // heads, v.shape[1] // heads
    q = q.view(b, heads, d, h, sy, w, sx)
    k = k.view(b, heads, d, h, w)
    v = v.view(b, heads, e, h, w)
    ny, nx = neighbours(h, kernel, q.device), neighbours(w, kernel, q.device)
    out = torch.empty(b, heads, e, h, sy, w, sx, dtype=q.dtype, device=q.device)
    for a in range(0, h, rows):                             # a few rows of cells at a time keeps memory small
        z = min(h, a + rows)
        yy, xx = ny[a:z][:, None, :, None], nx[None, :, None, :]
        kk = k[:, :, :, yy, xx].flatten(5).permute(0, 1, 3, 4, 2, 5)           # b n r w d K
        vv = v[:, :, :, yy, xx].flatten(5).permute(0, 1, 3, 4, 5, 2)           # b n r w K e
        qq = q[:, :, :, a:z].permute(0, 1, 3, 5, 4, 6, 2).flatten(4, 5)        # b n r w S d
        att = (qq @ kk.to(qq.dtype) * d ** -0.5).softmax(-1)
        r = att @ vv.to(att.dtype)                                             # b n r w S e
        out[:, :, :, a:z] = r.view(b, heads, z - a, w, sy, sx, e).permute(0, 1, 6, 2, 4, 3, 5)
    return out.reshape(b, heads * e, H, W)


def load(source: Path, weights: Path, device: str = "cpu"):
    """The upsampler from its own source with its released weights, working without NATTEN."""
    import torch
    if "natten" not in sys.modules:
        stub = types.ModuleType("natten")
        stub.na2d = None                                    # never called: the attention below takes its place
        sys.modules["natten"] = stub
    before = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    for k in before:
        del sys.modules[k]
    sys.path.insert(0, str(source))
    try:
        from src.layers import attentions
        from src.model.naf import NAF

        def forward(self, q, k, v, image=None, return_weights=False, **kw):
            if q.shape[-2] % k.shape[-2] or q.shape[-1] % k.shape[-1]:
                raise ValueError(f"NAF needs a multiple of the feature size, got {tuple(q.shape[-2:])} for {tuple(k.shape[-2:])}")
            return attend(q, k, v, self.num_heads, self.kernel_size[0])
        attentions.CrossAttention.forward = forward
        net = NAF()
    finally:
        sys.path.remove(str(source))
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).to(device)
