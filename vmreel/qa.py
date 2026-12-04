"""Stage 8: checks and review pictures.

The checks measure the finished PNGs, not the intermediate arrays: shifts are
recovered by matching patches of each eye against the centre view. A scene
passes when the focus is on the window, nothing drifts vertically, the depth
budget holds, and nothing in front of the window touches a side edge.

The pictures are for judging appearance, which numbers cannot: a wiggle GIF,
an anaglyph, free-viewing pairs, and enlarged crops of the largest depth edges.
"""

from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image, ImageCms, ImageDraw
from scipy import ndimage as ndi

from .color import resize_linear
from .scene import Scene


def measure_shift(template: np.ndarray, eye_spline: np.ndarray, x: float, y: float, guess, radius: int = 10, spread: bool = False):
    """Sub-pixel (dx, dy) that moves the patch of the centre view at (x, y) onto the eye image.

    A sloping surface stretches and shears its patch along the rows, and a
    rounded one bends it. The fit moves each pixel of the patch along its row
    by a quadratic in its offset (u, v) from the centre, and the whole patch up
    or down by dy. With a plain translation, or with stretch and shear alone,
    the fit reports part of the bend as vertical movement wherever the texture
    runs diagonally.

    With ``spread`` it also returns the standard error of dy from the fit. Along
    a single edge or a row of stripes a sideways error and a vertical one look
    alike, and the error is large there.
    """
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float64)
    weight = np.exp(-(xx**2 + yy**2) / (2 * (radius / 2) ** 2))
    patch = ndi.map_coordinates(template, [y + yy, x + xx], order=1, mode="nearest")
    u, v = xx / radius, yy / radius
    terms = [np.ones_like(xx), xx, yy, radius * u * u, radius * u * v, radius * v * v]  # row shift of each pixel
    p = np.zeros(len(terms) + 1)
    p[0], p[-1] = guess  # dx ... dy
    settle = np.diag([0.0] + [1.0] * (len(terms) - 1) + [0.0])
    for _ in range(20):
        coords = [y + yy + p[-1], x + xx + sum(c * t for c, t in zip(p[:-1], terms))]
        moved = ndi.map_coordinates(eye_spline, coords, order=3, mode="nearest", prefilter=False)
        gy, gx = np.gradient(moved)
        basis = np.stack([gx * t for t in terms] + [gy]).reshape(len(p), -1)
        wr = (weight * (moved - patch)).ravel()
        normal = (basis * weight.ravel()) @ basis.T
        normal += 1e-6 * np.trace(normal) * settle + 1e-12 * np.eye(len(p))
        step = -np.linalg.solve(normal, basis @ wr)
        p += np.clip(step, -2, 2)
        if np.abs(step[[0, -1]]).max() < 1e-3:
            break
    if not spread:
        return p[[0, -1]]
    residual = float((weight * (moved - patch) ** 2).sum()) / max(float(weight.sum()) - len(p), 1.0)
    sdy = float(np.sqrt(max(residual * np.linalg.inv(normal)[-1, -1], 0.0)))
    return p[0], p[-1], sdy


def pick_points(grey: np.ndarray, allowed: np.ndarray, design: np.ndarray, count: int) -> list[tuple[float, float]]:
    """Well-textured points spread over the depth range, away from occlusion edges."""
    gy, gx = np.gradient(ndi.gaussian_filter(grey, 1.0))
    sxx, syy, sxy = (ndi.gaussian_filter(v, 3.0) for v in (gx * gx, gy * gy, gx * gy))
    corner = 0.5 * (sxx + syy - np.sqrt((sxx - syy) ** 2 + 4 * sxy**2))  # smaller eigenvalue
    corner = np.where(allowed, corner, 0)
    peaks = (corner == ndi.maximum_filter(corner, 41)) & (corner > 0)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-corner[ys, xs])[:300]
    ys, xs = ys[order], xs[order]
    if len(ys) <= count:
        return list(zip(xs.astype(float), ys.astype(float)))
    # Keep the strongest point in each slice of the depth range.
    values = design[ys, xs]
    bins = np.linspace(values.min(), values.max() + 1e-6, count + 1)
    chosen = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        inside = np.nonzero((values >= lo) & (values < hi))[0]
        if len(inside):
            chosen.append(inside[0])
    for i in range(len(ys)):  # top up from the strongest remaining
        if len(chosen) >= count:
            break
        if i not in chosen:
            chosen.append(i)
    return [(float(xs[i]), float(ys[i])) for i in chosen]


def run(scene: Scene) -> dict:
    cfg = scene.cfg
    geo = scene.geometry
    ow, oh = geo.out_size
    vw, vh = geo.visible
    mx, my = (ow - vw) // 2, (oh - vh) // 2
    layers = np.load(scene.work / "matte.npz")
    log = scene.load_json("log.json")
    disparity_info = scene.load_json("disparity.json")

    left, right = Image.open(scene.eye_path("L")), Image.open(scene.eye_path("R"))
    centre = Image.open(scene.work / "center.png")
    failures, warnings = [], []

    for eye, img in (("L", left), ("R", right)):
        profile = img.info.get("icc_profile")
        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).strip() if profile else "none"
        if img.size != (ow, oh) or img.mode != "RGB" or "srgb" not in name.lower():
            failures.append(f"{eye} file is {img.size} {img.mode} profile {name}; expected {(ow, oh)} RGB sRGB")

    def to_out(arr, resample=Image.Resampling.BILINEAR):
        return resize_linear(arr.astype(np.float32), (ow, oh), box=geo.crop, resample=resample)

    design = to_out(layers["design"])
    edge_zone = to_out(layers["unknown"].astype(np.float32)) > 0.05
    grey = [np.asarray(im.convert("L"), dtype=np.float64) for im in (centre, left, right)]
    splines = [ndi.spline_filter(g, order=3) for g in grey[1:]]

    def measure(x, y):
        d = float(ndi.map_coordinates(design, [[y], [x]], order=1)[0])
        sl = measure_shift(grey[0], splines[0], x, y, (d / 2, 0), spread=True)
        sr = measure_shift(grey[0], splines[1], x, y, (-d / 2, 0), spread=True)
        return {
            "xy": [round(float(x), 1), round(float(y), 1)],
            "design": round(d, 2),
            "measured": round(float(sl[0] - sr[0]), 2),
            "vertical": round(float(sl[1] - sr[1]), 3),
            "vertical_error": round(float(np.hypot(sl[2], sr[2])), 3),
        }

    allowed = np.zeros((oh, ow), bool)
    allowed[my + 24 : oh - my - 24, mx + 24 : ow - mx - 24] = True
    allowed &= ~ndi.binary_dilation(edge_zone, iterations=16)
    points = [measure(x, y) for x, y in pick_points(grey[0], allowed, design, int(cfg["qa"]["points"]))]
    focus = [measure(*geo.working_to_output(p)) for p in disparity_info["focus_working_xy"]]

    worst_focus = max((abs(p["measured"]) for p in focus), default=0.0)
    if worst_focus > 0.3:
        failures.append(f"focus point is {worst_focus:.2f} px off the window (limit 0.3)")
    drift = max((abs(p["vertical"]) for p in points + focus), default=0.0)
    # A point drifts when its vertical offset passes the limit by more than twice its own measuring error.
    drifting = [p for p in points + focus if abs(p["vertical"]) - 2 * p["vertical_error"] > 0.15]
    if drifting:
        worst = max(drifting, key=lambda p: abs(p["vertical"]) - 2 * p["vertical_error"])
        failures.append(
            f"vertical drift {abs(worst['vertical']):.2f} ± {worst['vertical_error']:.2f} px at output {worst['xy']} (limit 0.15)"
        )
    mismatch = max((abs(p["measured"] - p["design"]) for p in points), default=0.0)
    if mismatch > 0.6:
        warnings.append(f"measured parallax differs from the design by up to {mismatch:.2f} px")

    visible = design[my : oh - my, mx : ow - mx]
    near, far = float(cfg["budget"]["near"]), float(cfg["budget"]["far"])
    top, bottom = float(np.percentile(visible, 99.9)), float(np.percentile(visible, 0.1))
    if top > near * 1.3 + 0.5:
        failures.append(f"near parallax {top:+.1f} px exceeds the budget {near:+.1f}")
    if bottom < far * 1.3 - 0.5:
        failures.append(f"far parallax {bottom:+.1f} px exceeds the budget {far:+.1f}")
    if disparity_info.get("limited_by"):
        warnings.append(f"depth budget limited by {disparity_info['limited_by']}")

    strip = 6  # the columns at each side edge, inside the guarded strip
    edge_max = float(max(visible[:, :strip].max(), visible[:, -strip:].max()))
    if edge_max > 0.5:
        failures.append(f"{edge_max:+.1f} px in front of the window at a side edge (limit +0.5)")

    stretch = 0.5 * np.abs(np.gradient(design, axis=1))
    stretch = float(np.percentile(stretch[~ndi.binary_dilation(edge_zone, iterations=3)], 99.9))
    if stretch > 0.5:
        warnings.append(f"texture stretched by up to {stretch * 100:.0f}% along rows")

    render = log.get("render", {})
    holes = render.get("holes_L", 0) + render.get("holes_R", 0)
    if holes > 50:
        warnings.append(f"{holes} pixels had no source and were filled by interpolation")
    if render.get("identity_error_mean_8bit", 0) > 0.5:
        warnings.append("centre view does not reproduce the photograph")
    if log.get("plate", {}).get("note"):
        warnings.append(log["plate"]["note"])
    if log.get("landmarks", {}).get("note"):
        warnings.append(log["landmarks"]["note"])
    if disparity_info["focus"].startswith("frame centre"):
        warnings.append("no face found and no focus.point set; the frame centre was used as the focus")

    ranked = sorted(points, key=lambda p: p["design"])
    details = {"near": ranked[-1] if ranked else None, "window": focus[0] if focus else None, "far": ranked[0] if ranked else None}
    verdict = "FAIL" if failures else ("WARN" if warnings else "PASS")
    checks = {
        "verdict": verdict,
        "failures": failures,
        "warnings": warnings,
        "details": details,
        "focus": focus,
        "points": points,
        "parallax_visible_p0.1_p99.9": [round(bottom, 2), round(top, 2)],
        "side_edge_max": round(edge_max, 2),
        "vertical_drift_max": round(drift, 3),
        "design_mismatch_max": round(mismatch, 2),
        "stretch_p99.9": round(stretch, 3),
        "revealed_share": [render.get("revealed_share_L"), render.get("revealed_share_R")],
    }
    (scene.qa / "checks.json").write_text(json.dumps(checks, indent=1))

    _wiggle(scene, left, right)
    _anaglyph(scene, grey)
    _pairs(scene, left, right)
    _crop_sheet(scene, [centre, left, right], _edge_sites(layers, geo, int(cfg["qa"]["crops"])), "edges.jpg")
    named = [(k, v) for k, v in details.items() if v]
    _crop_sheet(scene, [centre, left, right], [(v["xy"][0], v["xy"][1], f"{k}: design {v['design']:+.1f}, measured {v['measured']:+.1f} px") for k, v in named], "details.jpg", cross=True)

    return {
        "verdict": verdict,
        "failures": failures or None,
        "warnings": warnings or None,
        "near_detail": _describe(details["near"]),
        "window_detail": _describe(details["window"]),
        "far_detail": _describe(details["far"]),
        "vertical_drift_max_px": drift,
    }


def _describe(point: dict | None) -> str | None:
    if not point:
        return None
    return f"output xy {point['xy']}: measured {point['measured']:+.2f} px (design {point['design']:+.2f}), vertical {point['vertical']:+.3f}"


def _edge_sites(layers, geo, count: int) -> list[tuple[float, float, str]]:
    """The largest depth jumps, spread out over the frame, in output coordinates."""
    jump = layers["edge_jump"]
    x0, y0, x1, y1 = geo.visible_box_working()
    inside = np.zeros(jump.shape, bool)
    inside[max(int(y0), 0) : int(y1), max(int(x0), 0) : int(x1)] = True
    jump = np.where(inside, jump, 0)
    sites = []
    spacing = int(150 * geo.ws)
    work = jump.copy()
    for _ in range(count):
        if work.max() <= 0:
            break
        y, x = np.unravel_index(np.argmax(work), work.shape)
        ox, oy = geo.working_to_output([x, y])
        sites.append((float(ox), float(oy), f"jump {work[y, x]:.1f} px"))
        work[max(0, y - spacing) : y + spacing, max(0, x - spacing) : x + spacing] = 0
    return sites


def _crop_sheet(scene: Scene, images: list, sites: list, name: str, cross: bool = False) -> None:
    if not sites:
        return
    cw, ch, zoom = 132, 88, 3
    labels = ["centre", "left eye", "right eye"]
    sheet = Image.new("RGB", (3 * (cw * zoom + 8), len(sites) * (ch * zoom + 22)), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for row, (x, y, title) in enumerate(sites):
        left = int(np.clip(round(x) - cw // 2, 0, images[0].width - cw))
        top = int(np.clip(round(y) - ch // 2, 0, images[0].height - ch))
        for col, img in enumerate(images):
            crop = img.crop((left, top, left + cw, top + ch)).resize((cw * zoom, ch * zoom), Image.Resampling.NEAREST)
            px, py = col * (cw * zoom + 8), row * (ch * zoom + 22) + 18
            sheet.paste(crop, (px, py))
            if cross:
                cx, cy = px + (x - left) * zoom, py + (y - top) * zoom
                draw.line([cx - 14, cy, cx - 5, cy], fill=(0, 255, 0))
                draw.line([cx + 5, cy, cx + 14, cy], fill=(0, 255, 0))
                draw.line([cx, cy - 14, cx, cy - 5], fill=(0, 255, 0))
                draw.line([cx, cy + 5, cx, cy + 14], fill=(0, 255, 0))
            draw.text((px + 2, py - 15), f"{labels[col]}  ({left + cw // 2}, {top + ch // 2})  {title if col == 0 else ''}", fill=(235, 235, 235))
    sheet.save(scene.qa / name, quality=92)


def _wiggle(scene: Scene, left: Image.Image, right: Image.Image) -> None:
    size = (left.width // 2, left.height // 2)
    frames = [im.convert("RGB").resize(size, Image.Resampling.LANCZOS) for im in (left, right)]
    frames = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(scene.qa / "wiggle.gif", save_all=True, append_images=frames[1:], duration=220, loop=0)


def _anaglyph(scene: Scene, grey: list) -> None:
    rgb = np.dstack([grey[1], grey[2], grey[2]]).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(scene.qa / "anaglyph.jpg", quality=92)


def _pairs(scene: Scene, left: Image.Image, right: Image.Image) -> None:
    """Side-by-side pairs small enough to fuse by eye on a screen."""
    w = 560
    h = round(w * left.height / left.width)
    small = [im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS) for im in (left, right)]
    for name, order in (("pair_parallel.jpg", (0, 1)), ("pair_cross.jpg", (1, 0))):
        sheet = Image.new("RGB", (2 * w + 12, h), (0, 0, 0))
        sheet.paste(small[order[0]], (0, 0))
        sheet.paste(small[order[1]], (w + 12, 0))
        sheet.save(scene.qa / name, quality=92)
