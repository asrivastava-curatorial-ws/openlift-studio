"""Pure-PyTorch reference rasterizer with the same call signature as ``gsplat.rasterization``.

ONLY for automated tests on machines without a CUDA GPU (OPENLIFT_REFERENCE_RASTERIZER=1).
It reuses gsplat's own PyTorch reference projection/SH code and composites every
Gaussian densely (O(pixels × Gaussians)), so keep images tiny.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci, _spherical_harmonics


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, near_plane=0.01,
                  far_plane=1e10, sh_degree=None, packed=False, absgrad=False, rasterize_mode="classic",
                  render_mode="RGB", backgrounds=None, eps2d=0.3, **_):
    C = viewmats.shape[0]
    N = means.shape[0]
    covars, _ = _quat_scale_to_covar_preci(F.normalize(quats, dim=-1), scales, compute_covar=True,
                                           compute_preci=False, triu=False)
    radii, means2d, depths, conics, comp = _fully_fused_projection(
        means, covars, viewmats, Ks, width, height, eps2d=eps2d, near_plane=near_plane, far_plane=far_plane,
        calc_compensations=(rasterize_mode == "antialiased"))
    if means2d.requires_grad:
        means2d.retain_grad()
    if sh_degree is not None:
        campos = torch.linalg.inv(viewmats)[:, :3, 3]
        dirs = means[None, :, :] - campos[:, None, :]
        rgb = _spherical_harmonics(sh_degree, dirs, colors[None].expand(C, -1, -1, -1))
        rgb = torch.clamp_min(rgb + 0.5, 0.0)
    else:
        rgb = colors[None].expand(C, -1, -1)
    op = opacities[None].expand(C, N)
    if comp is not None:
        op = op * comp
    ys, xs = torch.meshgrid(torch.arange(height, dtype=means.dtype, device=means.device) + 0.5,
                            torch.arange(width, dtype=means.dtype, device=means.device) + 0.5, indexing="ij")
    pix = torch.stack([xs, ys], -1).reshape(-1, 2)
    P = pix.shape[0]
    images, accs, dmaps = [], [], []
    for c in range(C):
        idx = (radii[c] > 0).all(-1).nonzero()[:, 0]
        idx = idx[torch.argsort(depths[c, idx])]
        if idx.numel() == 0:
            images.append(torch.zeros(P, rgb.shape[-1], dtype=means.dtype))
            accs.append(torch.zeros(P, dtype=means.dtype))
            dmaps.append(torch.zeros(P, dtype=means.dtype))
            continue
        mu, con, o, col = means2d[c, idx], conics[c, idx], op[c, idx], rgb[c, idx]
        d = pix[:, None, :] - mu[None]
        sigma = 0.5 * (con[:, 0] * d[..., 0] ** 2 + con[:, 2] * d[..., 1] ** 2) + con[:, 1] * d[..., 0] * d[..., 1]
        alpha = torch.clamp(o[None] * torch.exp(-sigma), max=0.999)
        alpha = torch.where((sigma >= 0) & (alpha >= 1.0 / 255.0), alpha, torch.zeros_like(alpha))
        trans = torch.cumprod(torch.cat([torch.ones(P, 1, dtype=alpha.dtype), 1 - alpha[:, :-1]], 1), 1)
        w = alpha * trans
        img = (w[..., None] * col[None]).sum(1)
        acc = w.sum(1)
        if backgrounds is not None:
            img = img + (1 - acc)[:, None] * backgrounds[c]
        images.append(img)
        accs.append(acc)
        dmaps.append((w * depths[c, idx][None]).sum(1))
    img = torch.stack(images).reshape(C, height, width, -1)
    acc = torch.stack(accs).reshape(C, height, width, 1)
    dep = torch.stack(dmaps).reshape(C, height, width, 1)
    if render_mode in ("RGB+ED", "ED"):
        dep = dep / acc.clamp_min(1e-10)
    if render_mode == "RGB":
        out = img
    elif render_mode in ("D", "ED"):
        out = dep
    else:
        out = torch.cat([img, dep], -1)
    info = {"means2d": means2d, "radii": radii, "depths": depths, "conics": conics, "width": width,
            "height": height, "n_cameras": C, "gaussian_ids": None, "camera_ids": None, "opacities": op}
    return out, acc, info
