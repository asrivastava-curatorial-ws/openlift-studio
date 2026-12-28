"""360° picture → 3D place, on a room whose every distance is known: no model needed, only NumPy, SciPy and OpenCV."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from conftest import ADAPTERS

sys.path.insert(0, str(ADAPTERS))
import _ol  # noqa: E402
import picture_to_scene as S  # noqa: E402

RNG = np.random.default_rng(1)


def room(D):
    """6 × 4 × 3 m, seen from 1.6 m above its floor; a red pillar 1.3 m away; a window with sky. D: unit directions, Y up.
    → distance, is it a surface, colour"""
    lo, hi = np.array([-3, -1.6, -2.0]), np.array([3, 1.4, 2.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(D) > 1e-9, np.where(D > 0, hi / D, lo / D), 1e9)
    ax = t.argmin(-1)
    r = t.min(-1)
    P = D * r[..., None]
    uv = np.where((ax == 0)[..., None], P[..., [2, 1]], np.where((ax == 1)[..., None], P[..., [0, 2]], P[..., [0, 1]]))
    base = np.array([[200, 180, 150], [120, 110, 100], [150, 180, 210]])[ax]
    col = np.where((np.floor(uv * 2).sum(-1) % 2 > 0)[..., None], base, base * 0.72)
    c = np.array([0.836, -0.996])
    a, b = D[..., 0] ** 2 + D[..., 2] ** 2, D[..., 0] * c[0] + D[..., 2] * c[1]
    disc = b * b - a * (c @ c - 0.15 ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        tp = np.where(disc > 0, (b - np.sqrt(np.maximum(disc, 0))) / a, 1e9)
    hit = (tp > 0) & (tp < r)
    r = np.where(hit, tp, r)
    col = np.where(hit[..., None], np.array([200, 40, 40]), col)
    sky = ~hit & (ax == 2) & (D[..., 2] < 0) & (np.abs(P[..., 0] + 1.2) < 0.6) & (np.abs(P[..., 1] - 0.2) < 0.5)
    return r.astype(np.float32), ~sky, np.where(sky[..., None], [120, 180, 255], col).clip(0, 255).astype(np.uint8)


def paint_grey(rgb, mask):
    return np.where(mask[..., None], np.uint8(127), rgb)


@pytest.fixture(scope="module")
def place():
    h, w = 384, 768
    dirs = S.sphere_directions(h, w)
    dist, known, rgb = room(dirs)
    d2, back = S.build(rgb, dist, known, True, 2 * np.pi / w, 0.4, paint_grey)
    return dirs, dist, known, rgb, d2, back


def test_directions():
    d = S.sphere_directions(180, 360)
    assert np.allclose(np.linalg.norm(d, axis=-1), 1)
    assert np.allclose(d[89:91, 179:181].mean((0, 1)), [0, 0, -1], atol=1e-3), "the middle of the picture is straight ahead"
    assert d[90, 270, 0] > 0.99 and d[0, 0, 1] > 0.99, "right is +X, the top is up"


def test_distances_survive_and_the_sky_is_far(place):
    dirs, dist, known, rgb, d2, back = place
    away = np.abs(np.log(d2 / dist))[known]
    assert np.median(away) == 0 and np.percentile(away, 97) < 0.02            # only the pixels right at an edge change
    assert d2[~known].min() >= S.SKY * 0.99 or np.median(d2[~known]) >= S.SKY


def test_edges_are_found_and_receding_floors_are_not_edges(place):
    dirs, dist, known, rgb, d2, back = place
    far = S.jumps(d2, True)
    row = far[192]                                                            # at eye height: the pillar has two sides, the window two
    groups = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(int)])) == 1)
    assert len(groups) == 4, f"{len(groups)} edges at eye height"
    floor = np.zeros((200, 64), np.float32)
    floor[:] = (1.6 / np.sin(np.deg2rad(np.linspace(1.2, 60, 200))))[::-1, None]        # seen up to about a degree below the horizon
    assert not S.jumps(floor[::-1], False).any() and not S.jumps(floor, False).any()


def test_there_is_a_wall_behind_the_pillar(place):
    dirs, dist, known, rgb, d2, back = place
    colours, rear, strip = back
    red = (rgb == [200, 40, 40]).all(-1)
    level = np.abs(dirs[..., 1]) < 0.45                                       # not where it meets the floor or the ceiling
    assert strip[red & level].mean() > 0.95, "the pillar is thin: all of what it hides comes into view"
    behind = strip & red & (np.abs(dirs[..., 1]) < 0.3)
    t = np.where(dirs[..., 2] < -1e-6, -2.0 / np.minimum(dirs[..., 2], -1e-6), 1e9)       # the wall at z = −2
    err = np.abs(np.log(rear / t))[behind]
    assert np.percentile(err, 90) < 0.12, "the background goes on at about the wall's distance"
    assert (colours[strip & red] == 127).all(), "and is painted anew, not in the pillar's colour"


def looked_at_from(points, eye, cell=np.deg2rad(2.5)):
    """Which cells of a coarse globe around ``eye`` contain a point."""
    v = points - np.asarray(eye, np.float32)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    n = int(np.pi / cell)
    lat = np.minimum(n - 1, (np.arccos(np.clip(v[:, 1], -1, 1)) / cell).astype(int))
    around = np.maximum(3, (2 * n * np.sin((np.arange(n) + 0.5) * cell)).astype(int))
    lon = ((np.arctan2(v[:, 0], -v[:, 2]) / (2 * np.pi) + 0.5) * around[lat]).astype(int) % around[lat]
    seen = np.zeros((n, 2 * n), bool)
    seen[lat, lon] = True
    return sum(seen[i, :around[i]].sum() for i in range(n)) / around.sum()


def test_no_holes_when_the_head_moves(place):
    dirs, dist, known, rgb, d2, back = place
    front = S.splats(rgb, d2, dirs, True)
    rear = S.splats(back[0], back[1], dirs, True, only=back[2])
    n = len(front[0])
    assert 0.6 < n / (384 * 768) < 0.67, "evenly spread: 2/π of the picture's pixels, not crowded at the poles"
    both = np.concatenate([front[0], rear[0]])
    for eye in ((0, 0, 0), (0.35, 0, 0), (-0.35, 0.1, 0), (0, -0.2, 0.3)):
        assert looked_at_from(both, eye) == 1.0, eye
    assert looked_at_from(front[0], (0.35, 0, 0)) < 1.0, "the second layer is what closes them"
    assert np.allclose(np.linalg.norm(front[2], axis=-1), 1, atol=1e-5)


def test_splats_cover_the_surface_of_their_pixel():
    tu, tv = RNG.normal(size=(500, 3)).astype("f4"), RNG.normal(size=(500, 3)).astype("f4")
    s, q = S.disks(tu, tv, sigma=1.0, thin=1e-3)
    M = R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    e = np.exp(s)
    have = np.einsum("nij,nj,nkj->nik", M[:, :, :2], e[:, :2] ** 2, M[:, :, :2])
    want = np.einsum("ni,nj->nij", tu, tu) + np.einsum("ni,nj->nij", tv, tv)
    fits = e[:, 1] > 0.051 * e[:, 0]                                          # very thin slivers are widened on purpose
    assert fits.mean() > 0.9 and np.abs(have - want)[fits].max() < 1e-3
    n = np.cross(tu, tv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    assert np.abs(np.abs((M[:, :, 2] * n).sum(-1)) - 1).max() < 1e-3, "flat against the surface"


def test_quaternions_of_every_turn():
    M = R.random(2000, random_state=0).as_matrix()
    q = S.quaternions(M[:, :, 0], M[:, :, 1], M[:, :, 2])
    assert np.abs(R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix() - M).max() < 1e-5


def test_the_light_mesh_has_exact_outlines_and_no_cracks(place, tmp_path):
    import trimesh
    dirs, dist, known, rgb, d2, back = place
    import cv2
    edge = cv2.dilate(S.jumps(d2, True).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    g = S.grid_mesh(d2, dirs, True, edge)
    whole = 2 * (384 - 1) * 768
    assert len(g["plain"][1]) + len(g["near"][1]) == whole and len(g["near"][1]) == len(g["far"][1]) > 100
    seam = g["plain"][0][np.isclose(g["plain"][2][:, 0], 0)], g["plain"][0][np.isclose(g["plain"][2][:, 0], 1)]
    assert len(seam[0]) > 300 and np.allclose(np.sort(seam[0][:, 1]), np.sort(seam[1][:, 1]), atol=1e-4), "closed at the back"
    near, far = (np.linalg.norm(g[k][0], axis=-1).reshape(-1, 3) for k in ("near", "far"))
    assert (near.max(1) / near.min(1)).max() < 3 and (far.mean(1) > near.mean(1) * 1.03).all()
    inside = S.near_side(d2, 3, True)
    red = (rgb == [200, 40, 40]).all(-1)
    level = np.abs(dirs[..., 1]) < 0.45
    beside = (cv2.dilate(red.astype(np.uint8), np.ones((1, 5), np.uint8)) > 0) & ~(cv2.dilate(red.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0)
    rim = red & (cv2.dilate((~red).astype(np.uint8), np.ones((1, 5), np.uint8)) > 0)
    assert inside[rim & level].all() and not inside[beside & level].any(), "the outline follows the pillar to the pixel"
    f = tmp_path / "s.glb"
    n = S.write_mesh(f, [("picture", S.jpeg(rgb), None, [g["plain"]]), ("outlines", S.jpeg(rgb), inside, [g["near"]]), ("behind", S.jpeg(rgb), None, [g["far"]])])
    s = trimesh.load(f)
    assert sum(len(m.faces) for m in s.geometry.values()) == n and set(s.geometry) == {"picture", "outlines", "behind"}
    head = f.read_bytes()
    doc = json.loads(head[20:20 + int.from_bytes(head[12:16], "little")])
    assert sorted(m.get("alphaMode", "OPAQUE") for m in doc["materials"]) == ["MASK", "OPAQUE", "OPAQUE"]
    assert all(m["emissiveFactor"] == [1.0, 1.0, 1.0] for m in doc["materials"]), "looks the same without any lamps"


def test_a_photo_is_a_scene_in_one_direction(tmp_path):
    """The whole adapter with a stand-in for the depth model; also: written files, the floor's height, the reported kind."""
    from PIL import Image
    w, h, f = 300, 200, 0.7
    x, y = ((np.arange(w) + 0.5) / w - 0.5) / f, ((np.arange(h) + 0.5) / h - 0.5) / (f * w / h)
    D = np.stack(np.broadcast_arrays(x[None], -y[:, None], -np.ones((1, 1))), -1)
    D /= np.linalg.norm(D, axis=-1, keepdims=True)
    r, k, c = room(D)
    Image.fromarray(c).save(tmp_path / "photo.png")
    code = f"""
import sys, json, numpy as np
sys.path.insert(0, {str(ADAPTERS)!r})
import picture_to_scene as S
z = np.load({str(tmp_path / 'truth.npz')!r})
def look(rgb, fov=None):
    assert rgb.shape[:2] == (200, 300)
    return {{"points": z["p"], "mask": z["k"], "intrinsics": np.array([[{f}, 0, .5], [0, {f * w / h}, .5], [0, 0, 1]], np.float32)}}
S.moge = lambda spec: look
S.main()
"""
    np.savez(tmp_path / "truth.npz", p=(D * r[..., None] * [1, -1, -1]).astype(np.float32), k=k)
    spec = {"job_dir": str(tmp_path), "step_dir": str(tmp_path), "inputs": {"image": str(tmp_path / "photo.png")},
            "params": {"fill_behind": False, "scene_detail": 1024}, "outputs": {}, "models": {}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    import subprocess
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "spec.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    ev = [json.loads(x[5:]) for x in out.stdout.splitlines() if x.startswith("@@OL ")]
    arts = [e for e in ev if e["type"] == "artifact"]
    assert [a["kind"] for a in arts] == ["splat", "splat", "mesh"] and all(a["inside"] and a["up"] == "+Y" for a in arts)
    g = _ol.read_ply_gaussians(tmp_path / "outputs" / "photo_scene.ply")
    assert len(g["means"]) == w * h
    e = np.abs(np.linalg.norm(g["means"], axis=-1).reshape(h, w)[k] / r[k] - 1)
    assert np.percentile(e, 95) < 0.01
    assert (tmp_path / "outputs" / "photo_scene.spz").stat().st_size < (tmp_path / "outputs" / "photo_scene.ply").stat().st_size / 6
    assert any(e["type"] == "metric" and e["value"] == "flat picture" for e in ev)
