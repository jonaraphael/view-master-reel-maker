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
RELIEF_SCALE = 0.08  # fraction of the visible width: shapes wider than this are layout, narrower ones relief
RELIEF_RANGE = 2.5  # disparity px: steps well above this are edges between objects, not relief
RELIEF_STEP = 1.2  # disparity px: added relief rises no more than this within the matte's window, below its 0.6 x jump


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

    relief = float(cfg["curve"].get("relief", 1.0))
    gain = (np.interp(u_near, table_u, table_d) - np.interp(u_far, table_u, table_d)) / max(u_near - u_far, 1e-9)
    if relief != 1.0 and gain > 0:
        # Plain camera geometry at the curve's average gain: each object's own shape, uncompressed.
        lin = (gain * (u - u0)).astype(np.float32)
        # The shape is measured in plain geometry and added at the curve's own gain there, never below the average.
        local = np.gradient(table_d) / np.maximum(np.gradient(table_u), 1e-12)
        factor = np.maximum(np.interp(u, table_u, local) / gain, 1.0).astype(np.float32)
        shaped = add_relief(
            d, lin, relief, RELIEF_SCALE * (vx1 - vx0), float(budget["near"]), float(budget["far"]), geo.ws, factor
        )
        ends = {}
        for key in ("near", "far"):
            point = budget[f"{key}_point"]
            ends[key] = geo.to_working(point) if point else float(budget[f"{key}_percentile"])
        d = keep_ends(shaped, d, visible, focus_xy, ends, {"near": budget["near"], "far": budget["far"]})

    strength = float(cfg["curve"]["confidence"])
    if strength > 0 and conf.min() < 1:
        # Thin low-confidence strips are edge jitter; only broad doubtful areas lose relief.
        size = max(3, int(round(12 * geo.ws)) | 1)
        broad = ndi.gaussian_filter(ndi.grey_closing(conf, size=size), 4 * geo.ws)
        keep = 1 - strength * (1 - broad)
        low = ndi.gaussian_filter(d, 0.03 * w)
        d = low + keep * (d - low)

    for item in cfg["corrections"]:
        if item["op"] in DISPARITY_OPS:
            d = correct_disparity(d, item, geo)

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
    return _ease(d, near, far)


def _ease(d, near, far):
    """Values past the budget ease off toward 1.25 times it instead of running on."""
    if near > 0:
        soft = 0.25 * near
        over = d > near
        d = np.where(over, near + soft * (1 - np.exp(-(d - near) / soft)), d)
    if far < 0:
        soft = 0.25 * -far
        under = d < far
        d = np.where(under, far - soft * (1 - np.exp(-(far - d) / soft)), d)
    return d.astype(np.float32)


def add_relief(d, lin, relief, scale, near, far, fine=1.0, factor=1.0):
    """Give each object ``relief`` times the shape the curve gave it, without moving the object.

    ``lin`` is disparity in plain camera geometry. Its edge-aware smoothing keeps
    the layout: each object's mean depth, and the steps between objects. What lies
    above or below that layout is the object's own shape (a nose before the ears,
    an arm curving round), and ``relief - 1`` times it, times ``factor`` (the
    curve's gain relative to plain geometry, per pixel), is added to ``d``. With
    ``factor`` held at 1 or more, an object the curve compressed gets its shape
    back at the average gain. ``scale`` is the spatial scale in pixels; ``fine``
    the blur that keeps pixel-level noise of the depth model out of the shape.
    """
    if relief == 1.0:
        return d
    if relief < 0:
        raise ValueError("curve.relief must be 0 or more")
    shape_map = ndi.gaussian_filter(lin, fine)
    layout = edge_aware_smooth(shape_map, scale, RELIEF_RANGE)
    # Across an edge between objects (and a soft one: hair, blur) the layout lies part way between the two
    # sides, which would read as shape: a rim pushed forward on the near side, a moat behind it. The added
    # shape fades out wherever the depth steps by more than RELIEF_RANGE within a few pixels.
    reach = int(round(3 * fine)) * 2 + 1
    step = ndi.maximum_filter(shape_map, reach) - ndi.minimum_filter(shape_map, reach)
    keep = np.clip(2 - step / RELIEF_RANGE, 0, 1)
    keep = ndi.minimum_filter(keep, reach)
    added = (relief - 1) * factor * keep * (shape_map - layout)
    return _ease(d + limit_steps(d, added, 2 * max(2, int(round(2.5 * fine))) + 1, RELIEF_STEP), near, far)


def limit_steps(d, added, window, cap, rounds=6):
    """``added`` shrunk wherever ``d + added`` would rise by more than ``cap`` within ``window`` pixels.

    The matte stage reads a rise of ``layers.jump`` within a few pixels as an
    occlusion edge and follows weaker ones down to 0.6 of it. Shape amplified
    on fine detail (glasses, fingers, petals, strands of hair) would rise that
    steeply and gain a matte band and a fill: a halo. Where ``d`` already rises
    by more than ``cap``, the sum may rise no more than ``d`` does.
    """
    def rise(a):
        return ndi.maximum_filter(a, window) - ndi.minimum_filter(a, window)

    allowed = np.maximum(rise(d), cap) + 0.05
    out = np.asarray(added, dtype=np.float32).copy()
    for _ in range(rounds):
        over = rise(d + out) - allowed
        if over.max() <= 0:
            break
        shrink = np.clip(1 - over / np.maximum(rise(out), 1e-6), 0, 1)
        shrink = ndi.gaussian_filter(ndi.minimum_filter(shrink, 3 * window), window)
        out *= np.minimum(shrink, ndi.minimum_filter(shrink, window))
    return out


def keep_ends(new, old, visible, focus_xy, ends: dict, limits: dict | None = None) -> np.ndarray:
    """Put the focus back on the window, and keep the nearest and farthest details within reach of ``old``.

    Extra relief moves the focus point within its own object (an eye lies deeper
    than the face around it), and re-centring on it would carry the whole picture
    forward or back. Each side of the window is scaled instead. A side that came
    out shorter than in ``old`` is stretched back to it. A side that came out
    longer keeps its length up to the budget in ``limits`` and is scaled back to
    it beyond: with the eyes of the nearest face on the window, the curve has
    almost no near side, and the nose must still come forward. ``ends`` holds,
    for "near" and "far", a working-grid point or a percentile of the visible
    area; ``limits`` the budget for each, the ends of ``old`` when omitted.
    """
    def centred(a):
        return a - float(np.mean([sample(a, p, 3) for p in focus_xy]))

    def at(a, where):
        return float(np.percentile(a[visible], where)) if np.isscalar(where) else sample(a, where, 3)

    old, new = centred(old), centred(new)
    for side, key in ((1, "near"), (-1, "far")):
        ref, now = side * at(old, ends[key]), side * at(new, ends[key])
        if ref > 0 and now > 0:
            reach = max(ref, side * float(limits[key])) if limits else ref
            target = min(max(now, ref), reach)
            new = np.where(side * new > 0, new * (target / now), new)
    return new.astype(np.float32)


def edge_aware_smooth(values: np.ndarray, sigma_s: float, sigma_r: float) -> np.ndarray:
    """Bilateral filter on a coarse grid: neighbours within ``sigma_s`` px count when their value is within ``sigma_r``."""
    h, w = values.shape
    lo, hi = np.percentile(values, [0.05, 99.95])
    guide = np.clip(values, lo - 4 * sigma_r, hi + 4 * sigma_r)
    cs, cr = max(sigma_s / 2, 1.0), sigma_r / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gz = ((guide - guide.min()) / cr).astype(np.float32)
    cy, cx, cz = yy / cs, xx / cs, gz
    shape = (int(np.rint(cy.max())) + 1, int(np.rint(cx.max())) + 1, int(np.rint(cz.max())) + 1)
    cells = np.ravel_multi_index((np.rint(cy).astype(int), np.rint(cx).astype(int), np.rint(cz).astype(int)), shape)
    n = int(np.prod(shape))
    total = np.bincount(cells.ravel(), weights=values.ravel().astype(np.float64), minlength=n).reshape(shape)
    count = np.bincount(cells.ravel(), minlength=n).astype(np.float64).reshape(shape)
    total = ndi.gaussian_filter(total, 2.0, mode="constant")
    count = ndi.gaussian_filter(count, 2.0, mode="constant")
    at = np.stack([cy, cx, cz])
    num = ndi.map_coordinates(total, at, order=1, mode="nearest")
    den = ndi.map_coordinates(count, at, order=1, mode="nearest")
    return (num / np.maximum(den, 1e-9)).astype(np.float32)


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


DISPARITY_OPS = ("offset", "set", "lift", "ramp")


def correct_disparity(d: np.ndarray, item: dict, geo) -> np.ndarray:
    """One correction applied to disparity after the curve: ``offset``, ``set``, ``lift`` or ``ramp``.

    ``lift`` brings whatever lies behind ``value`` forward to it and leaves nearer
    things as they are: the background beside a person rises to the person's
    outline while the person keeps their shape. ``ramp`` adds a slope that runs
    from ``value[0]`` at the point ``from`` to ``value[1]`` at the point ``to``
    (source pixels), level beyond either end.
    """
    mask = region_mask(item["region"], geo, item.get("feather", 0))
    op = item["op"]
    if op == "offset":
        return d + mask * float(item["value"])
    if op == "set":
        return d * (1 - mask) + mask * float(item["value"])
    if op == "lift":
        return d + mask * np.maximum(float(item["value"]) - d, 0)
    if op == "ramp":
        a, b = (float(v) for v in item["value"])
        p0, p1 = geo.to_working(item["from"]), geo.to_working(item["to"])
        axis = p1 - p0
        yy, xx = np.mgrid[: d.shape[0], : d.shape[1]].astype(np.float32)
        t = np.clip(((xx - p0[0]) * axis[0] + (yy - p0[1]) * axis[1]) / max(float(axis @ axis), 1e-9), 0, 1)
        return d + mask * (a + (b - a) * t)
    raise ValueError(f"unknown disparity correction {op!r}")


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
    # A `scale` whose feather reaches the sky, or a plane extrapolated past it, would put pixels farther
    # than anything the model saw, below the far end the curve is built from, and shift the whole curve.
    return np.maximum(u * (1 - mask) + target * mask, float(u.min())).astype(np.float32)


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
