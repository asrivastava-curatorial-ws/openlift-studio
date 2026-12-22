"""Train a 3D Gaussian splat with gsplat from an undistorted COLMAP dataset.

Environment: gsplat.  Library: nerfstudio-project/gsplat 1.5.3 (Apache-2.0), used through
its public API (rasterization + MCMC/Default densification strategies) with the default
hyper-parameters of gsplat's own examples/simple_trainer.py.

Outputs: splat_path (scene.ply, Y-up), cameras_json, transform_json
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

import _ol
import _scene

SH_C0 = 0.28209479177387814


def ssim(img1, img2, window_size: int = 11):
    import torch
    import torch.nn.functional as F
    c = img1.shape[1]
    gauss = torch.exp(-((torch.arange(window_size, device=img1.device) - window_size // 2) ** 2) / (2 * 1.5 ** 2))
    gauss = (gauss / gauss.sum()).to(img1.dtype)
    w = (gauss[:, None] @ gauss[None, :])[None, None].expand(c, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    mu1 = F.conv2d(img1, w, padding=pad, groups=c)
    mu2 = F.conv2d(img2, w, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, w, padding=pad, groups=c) - mu1_sq
    s2 = F.conv2d(img2 * img2, w, padding=pad, groups=c) - mu2_sq
    s12 = F.conv2d(img1 * img2, w, padding=pad, groups=c) - mu12
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))).mean()


def load_images(views, downscale: int):
    """Photos (uint8 tensors), intrinsics, and object masks when the capture was masked (else None)."""
    import torch
    from PIL import Image
    imgs, Ks, masks = [], [], []
    for i, v in enumerate(views):
        with Image.open(v.path) as im:
            im = im.convert("RGB")
            K = v.K.copy()
            size = (im.width, im.height)
            if downscale > 1:
                w, h = max(1, im.width // downscale), max(1, im.height // downscale)
                K[0] *= w / im.width
                K[1] *= h / im.height
                im = im.resize((w, h), Image.BICUBIC)
                size = (w, h)
            arr = np.asarray(im, dtype=np.uint8).copy()
        imgs.append(torch.from_numpy(arr))
        Ks.append(torch.tensor(K, dtype=torch.float32))
        mp = v.path.parent.parent / "masks" / f"{v.name}.png"
        if mp.exists():
            with Image.open(mp) as mk:
                mk = mk.convert("L").resize(size, Image.NEAREST)
                masks.append(torch.from_numpy((np.asarray(mk) >= 128).astype(np.uint8)))
        else:
            masks.append(None)
        if i % 10 == 0:
            _ol.progress(0.02 * i / len(views), f"Loading images {i}/{len(views)}")
    if any(m is None for m in masks):
        masks = None
    return imgs, Ks, masks


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    dataset = Path(spec.outputs.get("dataset_dir") or "")
    if not (dataset / "sparse" / "0").exists():
        _ol.fail("No solved dataset found (camera solving step missing).")
    iters = int(p.get("iterations") or 30000)
    strategy_name = p.get("strategy", "mcmc")
    if strategy_name not in ("mcmc", "default"):
        _ol.warn(f"‘{strategy_name}’ is a LichtFeld strategy; gsplat uses MCMC instead.")
        strategy_name = "mcmc"
    cap = int(p.get("max_gaussians") or 1_000_000)
    sh_degree = int(p.get("sh_degree", 3))
    antialiased = bool(p.get("antialiased", True))
    downscale = int(os.environ.get("OPENLIFT_TEST_DOWNSCALE") or p.get("downscale", 1))
    reference = os.environ.get("OPENLIFT_REFERENCE_RASTERIZER") == "1"

    import torch
    from gsplat.strategy import DefaultStrategy, MCMCStrategy
    if reference:
        from _ref_raster import rasterization
        device = torch.device("cpu")
        _ol.warn("Using the slow CPU reference rasterizer (test mode).")
    else:
        if not torch.cuda.is_available():
            _ol.fail("PyTorch cannot see a CUDA GPU. Check the NVIDIA driver (nvidia-smi) and that this machine has an NVIDIA GPU.")
        from gsplat import rasterization
        device = torch.device("cuda")
        _ol.log(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    torch.manual_seed(int(p.get("seed", 42)))
    np.random.seed(int(p.get("seed", 42)))

    views, pts, rgb = _scene.load_dataset(dataset)
    T = _scene.normalizing_transform(views, pts)
    views, pts = _scene.apply_transform(views, pts, T)
    scene_scale = _scene.scene_extent(views) * 1.1
    imgs, Ks, masks = load_images(views, downscale)
    if masks is not None:
        _ol.log("Masked capture: the background is trained as transparent (random background colour per step)")
    viewmats = [torch.tensor(v.w2c, dtype=torch.float32) for v in views]
    n_views = len(views)
    _ol.log(f"{n_views} views, {len(pts)} SfM points, scene scale {scene_scale:.3f}")
    if len(pts) < 4:
        _ol.fail("The sparse point cloud is empty; camera solving did not triangulate points.")

    # ---- initialisation (as gsplat's simple_trainer: SfM points, KNN scales, random quats)
    from scipy.spatial import cKDTree
    mcmc = strategy_name == "mcmc"
    init_opa, init_scale = (0.5, 0.1) if mcmc else (0.1, 1.0)
    dist, _ = cKDTree(pts).query(pts, k=4)
    dist2_avg = (dist[:, 1:] ** 2).mean(axis=1).clip(min=1e-12)
    N = len(pts)
    means = torch.tensor(pts, dtype=torch.float32)
    scales = torch.log(torch.sqrt(torch.tensor(dist2_avg, dtype=torch.float32)) * init_scale)[:, None].repeat(1, 3)
    quats = torch.rand((N, 4))
    opacities = torch.logit(torch.full((N,), init_opa))
    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))
    colors[:, 0, :] = (torch.tensor(rgb, dtype=torch.float32) / 255.0 - 0.5) / SH_C0
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means), "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats), "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(colors[:, :1, :]), "shN": torch.nn.Parameter(colors[:, 1:, :]),
    }).to(device)
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / max(iters, 1)))
    # Scale the densification schedule with the run length (like gsplat's steps_scaler), but never
    # refine more often than every 50 steps: very short runs would otherwise grow without bound.
    f = iters / 30000.0
    refine_every = 100 if f >= 1 else max(50, int(100 * f))
    refine_start = max(100, int(500 * f))
    if mcmc:
        strategy = MCMCStrategy(cap_max=cap, refine_start_iter=refine_start, refine_stop_iter=int(25000 * f),
                                refine_every=refine_every, verbose=False)
    else:
        strategy = DefaultStrategy(refine_start_iter=refine_start, refine_stop_iter=int(15000 * f),
                                   reset_every=max(refine_every * 10, int(3000 * f)), refine_every=refine_every,
                                   absgrad=False, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale) if not mcmc else strategy.initialize_state()
    sh_interval = max(1, int(1000 * f))
    out_dir = spec.out_dir()
    cams_json = out_dir / "cameras.json"  # written early so live previews open at a photo's viewpoint
    _scene.save_cameras_json(cams_json, views, T)
    raster_mode = "antialiased" if antialiased else "classic"

    def export(path: Path) -> int:
        with torch.no_grad():
            k = (sh_degree + 1) ** 2 - 1
            return _ol.write_ply_gaussians(
                path, params["means"].detach().cpu().numpy(), params["scales"].detach().cpu().numpy(),
                torch.nn.functional.normalize(params["quats"].detach(), dim=-1).cpu().numpy(),
                params["opacities"].detach().cpu().numpy(), params["sh0"].detach().cpu().numpy(),
                params["shN"].detach().cpu().numpy() if k > 0 else None)

    previews = {s for s in (7000, 15000) if s < iters}
    t0 = time.monotonic()
    ema_loss, ema_psnr = None, None
    order = np.random.permutation(n_views)
    pos = 0
    for step in range(iters):
        if pos >= n_views:
            order, pos = np.random.permutation(n_views), 0
        i = int(order[pos])
        pos += 1
        gt = imgs[i].to(device, non_blocking=True).float() / 255.0
        H, W = gt.shape[:2]
        bg = None
        if masks is not None:   # object only: outside the mask the splat must be see-through
            bg = torch.rand(3, device=device)
            m = masks[i].to(device, non_blocking=True).float()[..., None]
            gt = gt * m + bg * (1.0 - m)
        sh_use = min(step // sh_interval, sh_degree)
        renders, alphas, info = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=torch.cat([params["sh0"], params["shN"]], 1),
            viewmats=viewmats[i][None].to(device), Ks=Ks[i][None].to(device), width=W, height=H,
            sh_degree=sh_use, packed=False, absgrad=False, rasterize_mode=raster_mode,
            near_plane=0.01, far_plane=1e10, backgrounds=None if bg is None else bg[None])
        strategy.step_pre_backward(params, optimizers, state, step, info)
        img = renders[0]
        l1 = (img - gt).abs().mean()
        s = ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1 - s)
        if mcmc:
            loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * torch.exp(params["scales"]).mean()
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        scheduler.step()
        if mcmc:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=scheduler.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        with torch.no_grad():
            mse = ((img - gt) ** 2).mean().item()
            psnr = -10 * math.log10(max(mse, 1e-10))
            ema_loss = loss.item() if ema_loss is None else 0.95 * ema_loss + 0.05 * loss.item()
            ema_psnr = psnr if ema_psnr is None else 0.95 * ema_psnr + 0.05 * psnr
        if step % 25 == 0 or step == iters - 1:
            el = time.monotonic() - t0
            rate = (step + 1) / max(el, 1e-6)
            eta = (iters - step - 1) / max(rate, 1e-6)
            _ol.progress(0.03 + 0.95 * (step + 1) / iters,
                         f"Step {step + 1}/{iters} · loss {ema_loss:.4f} · PSNR {ema_psnr:.1f} dB · "
                         f"{len(params['means']):,} splats · {rate:.1f} it/s · ETA {eta / 60:.0f} min")
        if step + 1 in previews:
            pv = out_dir / f"scene_preview_{step + 1}.ply"
            export(pv)
            _ol.artifact("splat", pv, f"Preview at {step + 1} steps", preview=True, up="+Y")

    train_s = time.monotonic() - t0
    # ---- evaluation on (up to 20) training views
    with torch.no_grad():
        idx = np.linspace(0, n_views - 1, min(20, n_views)).astype(int)
        psnrs = []
        for i in idx:
            gt = imgs[i].to(device).float() / 255.0
            H, W = gt.shape[:2]
            bg = None
            if masks is not None:
                bg = torch.zeros(3, device=device)
                gt = gt * masks[i].to(device).float()[..., None]
            r, _, _ = rasterization(means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
                                    opacities=torch.sigmoid(params["opacities"]),
                                    colors=torch.cat([params["sh0"], params["shN"]], 1),
                                    viewmats=viewmats[i][None].to(device), Ks=Ks[i][None].to(device), width=W, height=H,
                                    sh_degree=sh_degree, packed=False, rasterize_mode=raster_mode,
                                    backgrounds=None if bg is None else bg[None])
            mse = ((r[0].clamp(0, 1) - gt) ** 2).mean().item()
            psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    final = out_dir / "scene.ply"
    n_out = export(final)
    tjson = out_dir / "transform.json"
    tjson.write_text(json.dumps({"world_from_colmap": T.tolist(), "up": "+Y"}, indent=1))
    _ol.metric("psnr_train_views", round(float(np.mean(psnrs)), 2))
    _ol.metric("gaussians", n_out)
    _ol.metric("train_minutes", round(train_s / 60, 1))
    for pv in out_dir.glob("scene_preview_*.ply"):
        _ol.remove_artifact(pv)  # previews are superseded by the final file
        pv.unlink()
    _ol.artifact("splat", final, f"Gaussian splat ({n_out:,} splats)", count=n_out, up="+Y")
    _ol.output("splat_path", str(final))
    _ol.output("cameras_json", str(cams_json))
    _ol.output("transform_json", str(tjson))
    _ol.progress(1.0, f"Done · PSNR {np.mean(psnrs):.1f} dB on training views · {n_out:,} splats")


if __name__ == "__main__":
    main()
