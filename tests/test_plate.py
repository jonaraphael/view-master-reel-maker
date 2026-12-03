"""The plate is painted in tiles, so that a large canvas needs no more memory than a small one."""

import numpy as np
import pytest

from vmreel.plate import in_tiles, spans


@pytest.mark.parametrize("length", [1, 700, 1536, 1537, 1600, 2644, 2895, 3072, 3073, 6000])
def test_spans_cover_the_side_in_bounded_overlapping_tiles(length):
    tiles = spans(length, tile=1536, overlap=256)
    assert tiles[0][0] == 0 and tiles[-1][1] == length
    assert all(end - start == min(length, 1536) for start, end in tiles)
    assert all(a[1] - b[0] >= 256 for a, b in zip(tiles, tiles[1:]))
    assert all(a[0] < b[0] for a, b in zip(tiles, tiles[1:]))
    assert len(tiles) == 1 or length > 1536


def canvas(height, width, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_a_fill_that_changes_nothing_gives_the_picture_back_and_sees_no_tile_too_large():
    rgb8 = canvas(150, 230)
    mask = np.zeros((150, 230), bool)
    mask[20:140, 10:220] = True  # crosses every tile border
    seen = []

    def paint(image, hole):
        seen.append(hole.shape)
        return image.astype(np.float32) / 255

    out = in_tiles(rgb8, mask, paint, tile=64, overlap=16)
    assert np.array_equal(out, rgb8)
    assert len(seen) == len(spans(150, 64, 16)) * len(spans(230, 64, 16))
    assert all(h <= 64 and w <= 64 for h, w in seen)


def test_only_tiles_holding_part_of_the_mask_are_painted_and_only_the_mask_changes():
    rgb8 = canvas(150, 230, seed=1)
    mask = np.zeros((150, 230), bool)
    mask[5:30, 5:40] = True  # inside the first tile only
    calls = []

    def paint(image, hole):
        calls.append(hole.copy())
        return np.ones(image.shape, np.float32)

    out = in_tiles(rgb8, mask, paint, tile=64, overlap=16)
    assert len(calls) == 1 and calls[0].sum() == mask.sum()
    assert (out[mask] == 255).all()
    assert np.array_equal(out[~mask], rgb8[~mask])


def test_fills_of_neighbouring_tiles_cross_fade_over_what_they_share():
    rgb8 = np.zeros((40, 112, 3), np.uint8)
    mask = np.ones((40, 112), bool)
    levels = iter([0.2, 0.8])  # the left tile paints dark, the right tile light

    def paint(image, hole):
        return np.full(image.shape, next(levels), np.float32)

    (_, left_end), (right_start, _) = spans(112, 64, 16)
    row = in_tiles(rgb8, mask, paint, tile=64, overlap=16)[20, :, 0].astype(int)
    assert (row[:right_start] == 51).all() and (row[left_end:] == 204).all()
    shared = row[right_start:left_end]
    assert (np.diff(shared) >= 0).all() and 51 < shared[0] < shared[-1] < 204
