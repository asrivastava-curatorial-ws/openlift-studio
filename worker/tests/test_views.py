"""Several pictures of one object (2.7.1): Pixal3D's multi-view framing and weights, and the tool around it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "worker"))
import pixal3d_mesh as P  # noqa: E402
from openlift_worker.pipelines import CATALOG, StepError  # noqa: E402


def thing(w, h, size=(1200, 900), at=(600, 450)):
    a = np.zeros((size[1], size[0], 4), np.uint8)
    x, y = at
    a[y - h // 2:y + h // 2, x - w // 2:x + w // 2] = (200, 120, 40, 255)
    return Image.fromarray(a, "RGBA")


def box(im):
    ys, xs = np.nonzero(np.asarray(im)[:, :, 3] > 204)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def test_every_view_shows_the_object_as_tall_as_the_front_one():
    # a box 300 wide and 500 tall from the front, 450 wide from the side, photographed from further away and off-centre
    crops, notes = P.frame_views([thing(300, 500), thing(270, 300, at=(300, 600)), thing(180, 300, size=(800, 800))])
    heights = [box(c)[3] - box(c)[1] for c in crops]
    assert max(heights) - min(heights) <= 4 and not notes
    assert abs(heights[0] / 1024 - 1 / 1.1) < 0.01                       # as preprocess_image frames one picture
    tops = [box(c)[1] for c in crops]
    assert max(tops) - min(tops) <= 3
    assert all(c.size == (1024, 1024) for c in crops)


def test_a_much_wider_view_is_fitted_and_said():
    crops, notes = P.frame_views([thing(200, 500), thing(1000, 500)])
    x0, _, x1, _ = box(crops[1])
    assert x0 > 0 and x1 < 1024 and len(notes) == 1 and "smaller" in notes[0]


def test_the_orbits():
    assert P.ORBITS["right"] == (0, 90, 180, 270) and P.ORBITS["left"][:2] == (0, 270) and P.ORBITS["back"] == (0, 180)
    m = P.camera_to_world(90, 2.0)
    assert np.allclose(m[:3, 3], [2, 0, 0])                                  # to the right of someone facing the front
    for a in (0, 90, 180, 270, 37):
        r = P.camera_to_world(a, 1.0)[:3, :3]
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1)


def test_the_weights_of_both_sets_in_one_folder(tmp_path):
    one, mv = tmp_path / "one", tmp_path / "mv"
    for f, names in ((one, ["pipeline.json", "ckpts/dec.json", "ckpts/flow.json"]), (mv, ["pipeline_mv.json", "ckpts/flow_mv.json"])):
        for n in names:
            (f / n).parent.mkdir(parents=True, exist_ok=True)
            (f / n).write_text(n)
    got = P.combined([mv, one], tmp_path / "both")
    assert {q.name for q in (got / "ckpts").iterdir()} == {"dec.json", "flow.json", "flow_mv.json"} and (got / "pipeline_mv.json").exists()
    assert P.combined([one, one], tmp_path / "x") == one                    # the same snapshot is used as it is


def test_the_tool_takes_one_to_four_pictures(tmp_path):
    t = CATALOG["image_to_mesh_pixal"]
    pics = []
    for k in range(5):
        thing(10, 10).save(tmp_path / f"{k}.png")
        pics.append(str(tmp_path / f"{k}.png"))
    one = t.build({"image": pics[:1]}, t.resolve_params({}))
    assert "pixal3d-mv" not in one[-1].models and "pixal3d-mv" not in str(t.requirements({"image": pics[:1]}, t.resolve_params({})))
    four = [s for s in t.build({"image": pics[:4]}, t.resolve_params({})) if s.backend == "pixal3d"][0]
    assert "pixal3d-mv" in four.models and "4 views" in four.title
    t.validate({"image": pics[:4]}, t.resolve_params({}))
    with pytest.raises(StepError, match="one to four"):
        t.validate({"image": pics}, t.resolve_params({}))
    with pytest.raises(StepError, match="two pictures"):
        t.validate({"image": pics[:3]}, t.resolve_params({"view_angles": "back"}))


def test_pictures_made_earlier_come_first(tmp_path):
    import _ol
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    spec = _ol.Spec({"inputs": {"image": [str(a), str(b)]}, "outputs": {}})
    assert spec.pictures() == [a, b]
    spec = _ol.Spec({"inputs": {"image": [str(a), str(b)]}, "outputs": {"image_paths": [str(b), str(a)], "image_path": str(b)}})
    assert spec.pictures() == [b, a]
    assert _ol.Spec({"inputs": {"image": [str(a)]}, "outputs": {"image_path": str(b)}}).pictures() == [b]
