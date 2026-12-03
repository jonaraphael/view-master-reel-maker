"""Stage 5: split the picture into two soft layers along its occlusion edges.

Wherever disparity jumps by more than ``layers.jump``, the nearer surface must
slide over the farther one. Along each such edge this stage builds

* a front layer: a band of the near surface with a soft alpha matte solved
  from the photograph's colours, carrying the near side's disparity, and
* a back layer: the whole picture with the far surface continued underneath
  the band (colours come from the plate stage), carrying the far disparity.

Away from edges both layers hold the same pixels at the same disparity, so the
seams between them are exact. Depth maps place edges a few pixels off and blur
them; the matte takes the edge position from the image instead, and both
layers take their disparity from pixels safely on their own side.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse.linalg import LinearOperator, cg

from .color import to_srgb
from .disparity import edge_hold
from .ops import fill, smoothstep
from .scene import Scene

OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def closed_form_matte(image, unknown, known_alpha, prior, eps=1e-5, lam=2e-3, max_iter=250):
    """Solve the closed-form matting Laplacian (Levin et al.) on the unknown pixels only.

    ``image`` is sRGB-encoded float RGB; ``known_alpha`` fixes every pixel that is
    not unknown; ``prior`` is a weak guess that settles flat-coloured stretches.
    """
    h, w = unknown.shape
    if not unknown.any():
        return known_alpha.astype(np.float32)
    centres = ndi.binary_dilation(unknown, structure=np.ones((3, 3), bool))
    centres[[0, -1], :] = False
    centres[:, [0, -1]] = False
    cy, cx = np.nonzero(centres)
    stencil = np.zeros((25, h, w), dtype=np.float32)  # 5x5 neighbourhood weights per pixel
    eye3 = np.eye(3) * (eps / 9)
    eye9 = np.eye(9)
    for start in range(0, len(cy), 200_000):
        y, x = cy[start : start + 200_000], cx[start : start + 200_000]
        px = np.stack([image[y + dy, x + dx] for dy, dx in OFFSETS], axis=1).astype(np.float64)
        ci = px - px.mean(axis=1, keepdims=True)
        cov = ci.transpose(0, 2, 1) @ ci / 9 + eye3
        lap = eye9 - (1 + (ci @ np.linalg.inv(cov)) @ ci.transpose(0, 2, 1)) / 9
        for a, (ay, ax) in enumerate(OFFSETS):
            for b, (by, bx) in enumerate(OFFSETS):
                stencil[(by - ay + 2) * 5 + (bx - ax + 2), y + ay, x + ax] += lap[:, a, b]

    def apply(full):
        padded = np.pad(full, 2)
        out = np.zeros((h, w), dtype=np.float32)
        for o in range(25):
            oy, ox = o // 5, o % 5
            out += stencil[o] * padded[oy : oy + h, ox : ox + w]
        return out

    known = np.where(unknown, 0, known_alpha).astype(np.float32)
    rhs = -apply(known)[unknown].astype(np.float64) + lam * prior[unknown]
    diag = stencil[12][unknown].astype(np.float64) + lam
    scratch = np.zeros((h, w), dtype=np.float32)

    def matvec(vec):
        scratch[unknown] = vec
        return apply(scratch)[unknown].astype(np.float64) + lam * vec

    n = int(unknown.sum())
    system = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    precondition = LinearOperator((n, n), matvec=lambda v: v / diag, dtype=np.float64)
    solution, _ = cg(system, rhs, x0=prior[unknown].astype(np.float64), M=precondition, rtol=1e-4, maxiter=max_iter)
    alpha = known_alpha.astype(np.float32).copy()
    alpha[unknown] = np.clip((solution - 0.02) / 0.96, 0, 1)
    return alpha


def build(image_linear: np.ndarray, d: np.ndarray, ws: float, jump: float = 2.5, band: float = 10.0) -> dict:
    """Decompose a picture and its disparity map into front and back layer geometry.

    ``d`` is disparity in output pixels on the working grid; ``ws`` is working
    pixels per output pixel. Returns arrays on the working grid.
    """
    h, w = d.shape
    shift = 0.5 * ws  # working pixels one eye moves per pixel of disparity
    r = max(2, int(round(2.5 * ws)))
    rng = ndi.maximum_filter(d, 2 * r + 1) - ndi.minimum_filter(d, 2 * r + 1)
    # Hysteresis: an edge that clears the threshold anywhere is followed along its weaker
    # stretches, so a contour is layered as a whole instead of in dashes.
    strong = rng > jump
    labels, count = ndi.label(rng > 0.6 * jump, structure=np.ones((3, 3), bool))
    keep = np.zeros(count + 1, bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    core = keep[labels]
    empty = {
        "alpha": np.zeros((h, w), np.float32),
        "front_weight": np.zeros((h, w), np.float32),
        "d_front": d.astype(np.float32),
        "d_back": d.astype(np.float32),
        "plate_zone": np.zeros((h, w), bool),
        "far_valid": np.ones((h, w), bool),
        "unknown": np.zeros((h, w), bool),
        "design": d.astype(np.float32),
        "edge_jump": np.zeros((h, w), np.float32),
        "near": np.zeros((h, w), bool),
        "depth_in": np.zeros((h, w), np.float32),
        "reach": np.zeros((h, w), np.float32),
        "band_near": np.float32(0),
    }
    if not core.any():
        return empty

    big_max = ndi.maximum_filter(d, 4 * r + 1)
    big_min = ndi.minimum_filter(d, 4 * r + 1)
    mid = (big_max + big_min) / 2
    # The boundary is where disparity crosses the local midpoint inside the jump zone.
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    above = d > mid[iy, ix]
    change = np.zeros((h, w), bool)
    change[:, :-1] |= above[:, :-1] != above[:, 1:]
    change[:-1, :] |= above[:-1, :] != above[1:, :]
    boundary = change & ndi.binary_dilation(core, iterations=1)
    if not boundary.any():
        return empty

    # Each pixel takes its side from the nearest pixel hugging the boundary.
    seeds = ndi.binary_dilation(boundary, structure=np.ones((3, 3), bool))
    _, (sy, sx) = ndi.distance_transform_edt(~seeds, return_indices=True)
    near = above[sy, sx]
    db, (by, bx) = ndi.distance_transform_edt(~boundary, return_indices=True)
    db = db.astype(np.float32)
    jump_here = (big_max - big_min)[by, bx]
    reach = shift * jump_here * 1.15 + 1.5  # how far one eye slides the two sides apart, with margin

    band_far, band_near = band * ws, 0.6 * band * ws
    unknown = np.where(near, db <= band_near, db <= band_far)
    signed = np.where(near, db, -db)
    prior = smoothstep(-0.5 * band_far, 0.5 * band_near, signed)
    alpha = closed_form_matte(to_srgb(image_linear), unknown, near.astype(np.float32), prior)

    feather = 3 * ws
    opaque_to = band_near + 2 * reach + 2
    inner = np.where(near, 1 - smoothstep(0.0, 1.0, (db - opaque_to) / feather), 1.0)
    vicinity = np.where(near, db <= opaque_to + feather, unknown)
    front_weight = np.where(vicinity, inner, 0.0).astype(np.float32)

    plate_zone = (near & (db <= band_near + reach + 1)) | (unknown & (alpha > 0.02))
    far_valid = ~near & ~unknown
    near_valid = near & ~unknown
    if not far_valid.any() or not near_valid.any():
        return empty
    d_front = fill(d, near_valid)
    d_back = np.where(plate_zone | unknown, fill(d, far_valid), d).astype(np.float32)

    cover = alpha * front_weight
    design = np.where(vicinity, cover * d_front + (1 - cover) * d_back, d).astype(np.float32)
    return {
        "alpha": alpha.astype(np.float32),
        "front_weight": front_weight,
        "d_front": d_front.astype(np.float32),
        "d_back": d_back,
        "plate_zone": plate_zone,
        "far_valid": far_valid,
        "unknown": unknown,
        "design": design,
        "edge_jump": np.where(boundary, jump_here, 0).astype(np.float32),
        "near": near,
        "depth_in": np.where(near, db, 0).astype(np.float32),  # distance inside the near side
        "reach": reach.astype(np.float32),
        "band_near": np.float32(band_near),
    }


def run(scene: Scene) -> dict:
    cfg = scene.cfg["layers"]
    geo = scene.geometry
    image = np.load(scene.work / "image.npy")
    d = np.load(scene.work / "disparity.npy")
    layers = build(image, d, geo.ws, float(cfg["jump"]), float(cfg["band"]))
    taper = float(scene.cfg["edges"]["taper"])
    if taper > 0:
        # Disparities extended across an edge can overshoot; at the frame's side edges
        # nothing may end up in front of the window.
        guarded = edge_hold(geo, d.shape[1], taper) >= 1
        for key in ("d_front", "d_back", "design"):
            layers[key][:, guarded] = np.minimum(layers[key][:, guarded], 0)
    np.savez(scene.work / "matte.npz", **layers)
    _picture(scene, image, layers, geo)
    total = d.size
    jumps = layers["edge_jump"][layers["edge_jump"] > 0]
    return {
        "edge_pixels": int(jumps.size),
        "largest_jump_px": float(jumps.max()) if jumps.size else 0.0,
        "matting_band_share": float(layers["unknown"].sum() / total),
        "plate_share": float(layers["plate_zone"].sum() / total),
    }


def _picture(scene: Scene, image: np.ndarray, layers: dict, geo) -> None:
    """Front-layer coverage in magenta and the plate zone in cyan, over the dimmed photograph."""
    base = to_srgb(image) * 0.55
    cover = (layers["alpha"] * layers["front_weight"])[..., None]
    plate = layers["plate_zone"][..., None].astype(np.float32)
    rgb = base + cover * np.array([0.45, 0.0, 0.45]) + plate * np.array([0.0, 0.25, 0.25])
    rgb[layers["unknown"] & (ndi.laplace(layers["unknown"].astype(np.float32)) != 0)] = 1.0
    img = Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255))
    ow, oh = geo.out_size
    img.resize((ow, oh), Image.Resampling.LANCZOS, box=geo.crop).save(scene.qa / "matte.jpg", quality=88)
