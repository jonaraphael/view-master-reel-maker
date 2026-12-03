"""Stage 4: turn inverse depth into a centre-view disparity map in output pixels.

The map is designed, not just scaled. A monotone curve assigns more of the
depth budget to populated depths and less to the empty gaps between objects,
the focus point lands exactly on the reel window, and the nearest and farthest
important details land on the budget.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .ops import region_mask, sample, smoothstep, turbo
from .scene import Scene

EYE_BASE_M = 0.065
BINS = 1024


def run(scene: Scene) -> dict:
    cfg = scene.cfg
    geo = scene.geometry
    depth = np.load(scene.work / "depth.npz")
    meta = scene.load_json("depth.json")
    faces = scene.load_json("landmarks.json").get("faces", [])
    u = depth["inv"].astype(np.float32).copy()
    conf = depth["conf"].astype(np.float32)
    h, w = u.shape

    for item in cfg["corrections"]:
        if item["op"] in ("flatten", "plane", "scale"):
            u = _correct_depth(u, item, geo)

    vx0, vy0, vx1, vy1 = (int(round(v)) for v in geo.visible_box_working())
    visible = (slice(max(vy0, 0), min(vy1, h)), slice(max(vx0, 0), min(vx1, w)))

    focus_xy, focus_kind = _focus(cfg["focus"], faces, geo, visible)
    u0 = float(np.mean([sample(u, p, 3) for p in focus_xy]))

    weight = np.ones_like(u)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        yy, xx = np.ogrid[:h, :w]
        inside = ((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2 <= 1
        weight += cfg["curve"]["subject_weight"] * inside

    budget = cfg["budget"]
    uv = u[visible]
    u_near = sample(u, geo.to_working(budget["near_point"]), 3) if budget["near_point"] else float(
        np.percentile(uv, budget["near_percentile"])
    )
    u_far = sample(u, geo.to_working(budget["far_point"]), 3) if budget["far_point"] else float(
        np.percentile(uv, budget["far_percentile"])
    )

    # Inverse depth is normalised by the width of the picture the model saw: the photograph after its quarter turns.
    seen_width = geo.data.get("level_size", geo.data["source_size"])[0]
    natural = EYE_BASE_M * seen_width * geo.data["scale"] if meta.get("metric") else None
    table_u, table_d, info = design_curve(
        uv,
        weight[visible],
        u0,
        u_near,
        u_far,
        near=float(budget["near"]),
        far=float(budget["far"]),
        equalize=float(cfg["curve"]["equalize"]),
        max_ratio=float(budget["max_ratio"]),
        natural=natural,
        max_hyper=float(budget.get("max_hyper", 12.0)),
    )
    d = apply_curve(u, table_u, table_d, float(budget["near"]), float(budget["far"]))

    strength = float(cfg["curve"]["confidence"])
    if strength > 0 and conf.min() < 1:
        # Thin low-confidence strips are edge jitter; only broad doubtful areas lose relief.
        size = max(3, int(round(12 * geo.ws)) | 1)
        broad = ndi.gaussian_filter(ndi.grey_closing(conf, size=size), 4 * geo.ws)
        keep = 1 - strength * (1 - broad)
        low = ndi.gaussian_filter(d, 0.03 * w)
        d = low + keep * (d - low)

    for item in cfg["corrections"]:
        if item["op"] in ("offset", "set"):
            mask = region_mask(item["region"], geo, item.get("feather", 0))
            value = float(item["value"])
            d = d + mask * value if item["op"] == "offset" else d * (1 - mask) + mask * value

    d = d - float(np.mean([sample(d, p, 3) for p in focus_xy]))

    taper = float(cfg["edges"]["taper"])
    if taper > 0:
        d = _taper(d, geo, taper)

    d = d.astype(np.float32)
    np.save(scene.work / "disparity.npy", d)
    dv = d[visible]
    pct = np.percentile(dv, [0.1, 1, 50, 99, 99.9])
    summary = {
        "focus": focus_kind,
        "focus_source_xy": [[round(float(v), 1) for v in geo.to_source(p)] for p in focus_xy],
        "focus_working_xy": [[float(v) for v in p] for p in focus_xy],
        "range_px": [round(float(dv.min()), 2), round(float(dv.max()), 2)],
        "percentiles_0.1_1_50_99_99.9": [round(float(v), 2) for v in pct],
        "gain_near_over_far": info["ratio"],
        "hyperstereo_factor": info["hyper"],
        "limited_by": info["limited_by"],
    }
    scene.save_json("disparity.json", summary)
    _picture(scene, d, geo, focus_xy, budget)
    summary.pop("focus_working_xy")
    return summary


def design_curve(u, weight, u0, u_near, u_far, near, far, equalize, max_ratio, natural=None, max_hyper=12.0):
    """Build the lookup table from inverse depth to disparity.

    Returns ``(table_u, table_d, info)``. The table is monotone, passes through
    zero at ``u0``, and reaches ``near`` at ``u_near`` and ``far`` at ``u_far``
    unless a limit binds.
    """
    u = np.asarray(u, dtype=np.float64).ravel()
    lo, hi = np.percentile(u, [0.05, 99.95])
    lo, hi = min(lo, u_far, u0), max(hi, u_near, u0)
    info = {"ratio": 1.0, "hyper": None, "limited_by": None}
    if hi - lo < 1e-9:
        info["limited_by"] = "flat scene"
        return np.array([lo, lo + 1.0]), np.zeros(2), info

    hist, edges = np.histogram(u, bins=BINS, range=(lo, hi), weights=np.asarray(weight).ravel())
    hist = ndi.gaussian_filter1d(hist.astype(np.float64), BINS / 64, mode="nearest")
    hist = hist / max(hist.mean(), 1e-12)
    slope = (1 - equalize) + equalize * np.clip(hist, 0.15, 4.0)
    v = np.concatenate([[0.0], np.cumsum(slope) * (edges[1] - edges[0])])

    def v_of(x):
        return np.interp(x, edges, v)

    v0 = v_of(u0)
    vn, vf = v_of(u_near) - v0, v_of(u_far) - v0
    span = max(vn, 0) - min(vf, 0)
    if span < 1e-9:
        info["limited_by"] = "flat scene"
        return edges, np.zeros_like(edges), info
    delta = 0.08 * span
    rel = v - v0

    def integrate(g_near, g_far):
        gain = g_far + (g_near - g_far) * smoothstep(-delta, delta, rel).astype(np.float64)
        steps = 0.5 * (gain[1:] + gain[:-1]) * np.diff(rel)
        table = np.concatenate([[0.0], np.cumsum(steps)])
        return table - np.interp(0.0, rel, table)

    eps = 0.02 * span
    has_near, has_far = vn > eps, vf < -eps
    g_near = near / vn if has_near else None
    g_far = far / vf if has_far else None
    if g_near is None:
        g_near = g_far
    if g_far is None:
        g_far = g_near
    for _ in range(12):  # the blend between the two gains shifts both ends slightly; iterate it out
        table = integrate(g_near, g_far)
        if has_near:
            g_near *= near / max(np.interp(vn, rel, table), 1e-9)
        if has_far:
            g_far *= far / min(np.interp(vf, rel, table), -1e-9)
        if not has_near:
            g_near = g_far
        if not has_far:
            g_far = g_near
        if g_near > max_ratio * g_far:
            g_near, info["limited_by"] = max_ratio * g_far, "gain ratio (near side reduced)"
        elif g_far > max_ratio * g_near:
            g_far, info["limited_by"] = max_ratio * g_near, "gain ratio (far side reduced)"
    table = integrate(g_near, g_far)

    if natural:
        reach = np.interp(vn, rel, table) - np.interp(vf, rel, table)
        hyper = reach / max(natural * (u_near - u_far), 1e-9)
        if hyper > max_hyper:
            table *= max_hyper / hyper
            info["limited_by"] = f"hyperstereo cap {max_hyper:g}x"
            hyper = max_hyper
        info["hyper"] = round(float(hyper), 2)
    info["ratio"] = round(float(g_near / g_far), 2)
    return edges, table, info


def apply_curve(u, table_u, table_d, near, far):
    """Look disparity up, continuing linearly past the table and easing off past the budget."""
    d = np.interp(u, table_u, table_d)
    for end, sign in ((0, -1), (-1, 1)):
        a, b = (0, 1) if end == 0 else (-2, -1)
        step = table_u[b] - table_u[a]
        slope = (table_d[b] - table_d[a]) / step if step > 0 else 0.0
        beyond = (u < table_u[0]) if end == 0 else (u > table_u[-1])
        d = np.where(beyond, table_d[end] + slope * (u - table_u[end]), d)
    if near > 0:
        soft = 0.25 * near
        over = d > near
        d = np.where(over, near + soft * (1 - np.exp(-(d - near) / soft)), d)
    if far < 0:
        soft = 0.25 * -far
        under = d < far
        d = np.where(under, far - soft * (1 - np.exp(-(far - d) / soft)), d)
    return d.astype(np.float32)


def _focus(cfg: dict, faces: list, geo, visible) -> tuple[list, str]:
    mode = cfg["mode"]
    if mode == "point" or (mode == "auto" and cfg["point"]):
        if not cfg["point"]:
            raise ValueError("focus.mode point needs focus.point")
        return [geo.to_working(cfg["point"])], "point"
    if faces and mode in ("auto", "eyes"):
        index = cfg["face"] if cfg["face"] is not None else int(
            np.argmax([(f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) for f in faces])
        )
        return [np.array(p, dtype=float) for p in faces[index]["pupils"]], "eyes"
    if mode == "eyes":
        raise ValueError("focus.mode eyes but no face was found; set focus.point")
    ys, xs = visible
    centre = np.array([(xs.start + xs.stop) / 2, (ys.start + ys.stop) / 2])
    return [centre], "frame centre (no face found; set focus.point)"


def _correct_depth(u: np.ndarray, item: dict, geo) -> np.ndarray:
    mask = region_mask(item["region"], geo, item.get("feather", 0))
    hard = region_mask(item["region"], geo) > 0.5
    if not hard.any():
        return u
    if item["op"] == "flatten":
        target = np.full_like(u, np.median(u[hard]))
    elif item["op"] == "scale":
        mid = np.median(u[hard])
        target = mid + (u - mid) * float(item.get("value", 1.0))
    else:  # plane: continue the surrounding surface through the region (pictures, mirrors, screens)
        ring = ndi.binary_dilation(hard, iterations=max(2, int(6 * geo.f))) & ~hard
        ys, xs = np.nonzero(ring)
        design = np.column_stack([xs, ys, np.ones_like(xs)]).astype(np.float64)
        coeff, *_ = np.linalg.lstsq(design, u[ring].astype(np.float64), rcond=None)
        yy, xx = np.mgrid[: u.shape[0], : u.shape[1]]
        target = (coeff[0] * xx + coeff[1] * yy + coeff[2]).astype(np.float32)
    return (u * (1 - mask) + target * mask).astype(np.float32)


EDGE_GUARD = 8  # output pixels inside each side edge that stay fully at or behind the window


def edge_hold(geo, width: int, fraction: float) -> np.ndarray:
    """Per column: 1 where nothing may sit in front of the window, easing to 0 inside the frame.

    The hold is complete over the bleed and the first few visible pixels, since the
    reel's aperture does not land on an exact pixel column.
    """
    x0, _, x1, _ = geo.visible_box_working()
    xx = np.arange(width, dtype=np.float32)
    inward = np.minimum(xx - x0, x1 - xx) - EDGE_GUARD * geo.ws  # distance inside the guarded strip
    return 1 - smoothstep(0.0, max(fraction * (x1 - x0), 1e-6), inward)


def _taper(d: np.ndarray, geo, fraction: float) -> np.ndarray:
    """Ease anything in front of the window back to it at the left and right edges."""
    return d - np.maximum(d, 0) * edge_hold(geo, d.shape[1], fraction)[None, :]


def _picture(scene: Scene, d: np.ndarray, geo, focus_xy, budget: dict) -> None:
    ow, oh = geo.out_size
    crop = Image.fromarray(d).resize((ow // 2, oh // 2), Image.Resampling.BILINEAR, box=geo.crop)
    arr = np.asarray(crop)
    lo, hi = min(float(budget["far"]) * 1.25, -1e-3), max(float(budget["near"]) * 1.25, 1e-3)
    t = np.where(arr >= 0, 0.5 + 0.5 * arr / hi, 0.5 - 0.5 * arr / lo)
    rgb = turbo(t)
    zero = ndi.binary_dilation(np.abs(arr) < 0.15) & (np.abs(ndi.sobel(arr, 0)) + np.abs(ndi.sobel(arr, 1)) > 1e-3)
    rgb[zero] = 255
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    for p in focus_xy:
        x, y = geo.working_to_output(p) / 2
        draw.line([x - 9, y, x + 9, y], fill=(255, 255, 255), width=2)
        draw.line([x, y - 9, x, y + 9], fill=(255, 255, 255), width=2)
    vw, vh = geo.visible
    mx, my = (ow - vw) / 4, (oh - vh) / 4
    draw.rectangle([mx, my, ow / 2 - mx, oh / 2 - my], outline=(255, 255, 255))
    draw.rectangle([0, 0, 330, 16], fill=(0, 0, 0))
    draw.text(
        (4, 2),
        f"disparity px  min {arr.min():+.1f}  max {arr.max():+.1f}  white = window  + = focus",
        fill=(255, 255, 255),
    )
    img.save(scene.qa / "disparity.jpg", quality=90)
