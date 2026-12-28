"""Image Studio → Change part of a picture, without its models: which pixels are replaced and which are not.

Before 2.7 was finished, taking a small thing out of a large photo left its faint outline: the last step blended with a
mask that was blurred in proportion to the whole photo, so in small parts the old picture shone through."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters"))
import image_fill  # noqa: E402

NEW = (200, 10, 30)


class Flat:
    """Fills with one colour, as LaMa does with a guess: the marked part is new, the rest comes back as it was."""

    def __init__(self):
        self.seen = []

    def fill(self, image, mask, max_side=1280):
        self.seen.append((image.size, np.asarray(mask).copy()))
        a = np.asarray(image).copy()
        a[np.asarray(mask) > 20] = NEW
        return Image.fromarray(a)


@pytest.fixture
def photo():
    return Image.fromarray(np.random.default_rng(1).integers(0, 256, (1600, 2800, 3), np.uint8))


def marks(*boxes, size=(1600, 2800)):
    m = np.zeros(size, np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 255
    return m


def test_nothing_of_the_old_picture_shines_through_and_nothing_else_changes(photo):
    m = marks((300, 300, 305, 420), (1000, 900, 1040, 940), (2000, 200, 2600, 900))     # a thin pole, a bin, a van
    net = Flat()
    after, before = np.asarray(image_fill.take_out(net, photo, Image.fromarray(m))), np.asarray(photo)
    assert (after[m > 0] == NEW).all(), "the old picture is still visible inside the part"
    far = cv2.dilate(m, np.ones((9, 9), np.uint8)) == 0
    assert (after[far] == before[far]).all(), "a pixel away from the part changed"
    assert len(net.seen) == 3 and max(net.seen[0][0]) < 300, "small things are filled in a small window, at full sharpness"


def test_a_filled_part_is_background_for_the_next(photo):
    net = Flat()
    image_fill.take_out(net, photo, Image.fromarray(marks((500, 500, 560, 560), (640, 480, 940, 780))))
    (_, first), (_, second) = net.seen
    assert first[:, -60:].any(), "the large part is still unknown while the small one beside it is filled"
    x = 640 - round(0.6 * 300)                                                # where the second window starts
    assert not second[:, : 560 - x - 6].any(), "the small one is filled by then"


def test_parts_that_touch_belong_together(photo):
    assert len(image_fill.spots(Image.fromarray(marks((100, 100, 200, 200), (210, 100, 300, 200))))) == 1
    parts = image_fill.spots(Image.fromarray(marks((100, 100, 200, 200), (900, 100, 1000, 180))))
    assert [b for b, _ in parts] == [(900, 100, 1000, 180), (100, 100, 200, 200)]          # the smallest first


def test_painted_parts_cover_the_old_picture_and_fade_out_around_it(photo):
    small, new = photo.crop((0, 0, 400, 300)), Image.new("RGB", (400, 300), NEW)
    m = marks((100, 100, 108, 200), size=(300, 400))
    after, before = np.asarray(image_fill.put_back(small, new, Image.fromarray(m), 10)), np.asarray(small)
    assert (after[m > 0] == NEW).all()
    assert (after[:, 120:] == before[:, 120:]).all() and (after[:, :88] == before[:, :88]).all()
    exact = np.asarray(image_fill.put_back(small, new, Image.fromarray(m), 0))
    assert (exact[m > 0] == NEW).all() and (exact[m == 0] == before[m == 0]).all()
