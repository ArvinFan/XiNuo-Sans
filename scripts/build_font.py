import json
import math
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.ttGlyphPen import TTGlyphPen

ROOT = Path(r"C:\AI\learn\DoraLearn\XiNuo-Sans")
WORK_DIR = ROOT / "work"
GLYPHS_DIR = WORK_DIR / "glyphs"
MANIFEST_PATH = WORK_DIR / "glyph_manifest.json"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_FONT = Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf")
OUT_TTF = OUTPUT_DIR / "XiNuo-Sans-Regular.ttf"
OUT_WOFF2 = OUTPUT_DIR / "XiNuo-Sans-Regular.woff2"
STATS_JSON = OUTPUT_DIR / "glyph_stats.json"

EXCLUDE_CHARS = {"n", "临", "儿", "区"}


def imread_gray_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read {path}")
    return img


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF


def is_latin_upper(ch: str) -> bool:
    return "A" <= ch <= "Z"


def is_latin_lower(ch: str) -> bool:
    return "a" <= ch <= "z"


def is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def signed_area(pts):
    """Positive = CCW, Negative = CW in Y-up coordinates."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area * 0.5


def turning_angle_deg(p_prev, p_curr, p_next):
    v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
    v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
    l1 = math.hypot(v1x, v1y)
    l2 = math.hypot(v2x, v2y)
    if l1 < 1e-6 or l2 < 1e-6:
        return 0.0
    dot = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
    return math.degrees(math.acos(dot))


def add_smooth_contour(pen: TTGlyphPen, pts, corner_deg: float = 60.0):
    """
    Emit a closed TrueType quadratic contour using sharp-corner detection:
    - vertices with turning angle > corner_deg stay on-curve
    - smoother vertices become off-curve B-spline points
    """
    n = len(pts)
    if n < 3:
        return

    # Deduplicate consecutive identical integer points
    clean = []
    for p in pts:
        rp = (int(round(p[0])), int(round(p[1])))
        if not clean or rp != clean[-1]:
            clean.append(rp)
    if len(clean) >= 2 and clean[-1] == clean[0]:
        clean.pop()
    if len(clean) < 3:
        return

    n = len(clean)
    is_corner = [False] * n
    for i in range(n):
        ang = turning_angle_deg(clean[(i - 1) % n], clean[i], clean[(i + 1) % n])
        if ang > corner_deg:
            is_corner[i] = True

    if not any(is_corner):
        # All off-curve closed TrueType quadratic spline
        pen.qCurveTo(*clean, None)
        pen.closePath()
        return

    # Rotate so we start at the first corner
    start = is_corner.index(True)
    ordered = clean[start:] + clean[:start]
    flags = is_corner[start:] + is_corner[:start]

    pen.moveTo(ordered[0])
    off_curve = []
    for i in range(1, n):
        if flags[i]:
            if off_curve:
                pen.qCurveTo(*off_curve, ordered[i])
                off_curve = []
            else:
                pen.lineTo(ordered[i])
        else:
            off_curve.append(ordered[i])

    # Close back to ordered[0]
    if off_curve:
        pen.qCurveTo(*off_curve, ordered[0])
    else:
        pen.lineTo(ordered[0])
    pen.closePath()


def group_bands(indices, max_thick=10):
    if len(indices) == 0:
        return []
    bands = []
    start = prev = int(indices[0])
    for idx in indices[1:]:
        idx = int(idx)
        if idx <= prev + 1:
            prev = idx
        else:
            if prev - start + 1 <= max_thick:
                bands.append((start, prev))
            start = prev = idx
    if prev - start + 1 <= max_thick:
        bands.append((start, prev))
    return bands


def strip_grid_borders(ink: np.ndarray) -> np.ndarray:
    """
    Remove thin straight grid-cell border lines (vertical & horizontal) anywhere inside
    the outer 22% margins, preserving crossing strokes and dropping detached outer slivers.
    """
    out = ink.copy()
    h, w = out.shape
    if h < 20 or w < 20:
        return out
    total_ink = max(1.0, float((out > 0).sum()))

    # 1. Outer vertical grid bands (scan outer 22% left and right without breaking at edge)
    col_cov = (out > 0).mean(axis=0)
    margin_x = int(round(0.22 * w))
    v_idx = [x for x in range(w) if (x <= margin_x or x >= w - 1 - margin_x) and col_cov[x] >= 0.62]
    for c0, c1 in group_bands(v_idx, max_thick=10):
        left_ref = max(0, c0 - 3)
        right_ref = min(w - 1, c1 + 3)
        has_l = (out[:, left_ref] > 0) if c0 >= 3 else np.zeros(h, dtype=bool)
        has_r = (out[:, right_ref] > 0) if c1 + 3 < w else np.zeros(h, dtype=bool)
        crossing = (has_l | has_r).astype(np.uint8).reshape(-1, 1)
        crossing_dil = cv2.dilate(crossing, np.ones((7, 1), np.uint8)).reshape(-1) > 0
        out[~crossing_dil, c0:c1 + 1] = 0
        if c1 <= margin_x and c0 > 0:
            if float((out[:, :c0] > 0).sum()) / total_ink < 0.08:
                out[:, :c0] = 0
        elif c0 >= w - 1 - margin_x and c1 < w - 1:
            if float((out[:, c1 + 1:] > 0).sum()) / total_ink < 0.08:
                out[:, c1 + 1:] = 0

    # 2. Outer horizontal grid bands (scan outer 22% top and bottom without breaking at edge)
    row_cov = (out > 0).mean(axis=1)
    margin_y = int(round(0.22 * h))
    h_idx = [y for y in range(h) if (y <= margin_y or y >= h - 1 - margin_y) and row_cov[y] >= 0.62]
    for r0, r1 in group_bands(h_idx, max_thick=10):
        top_ref = max(0, r0 - 3)
        bot_ref = min(h - 1, r1 + 3)
        has_t = (out[top_ref, :] > 0) if r0 >= 3 else np.zeros(w, dtype=bool)
        has_b = (out[bot_ref, :] > 0) if r1 + 3 < h else np.zeros(w, dtype=bool)
        crossing = (has_t | has_b).astype(np.uint8).reshape(1, -1)
        crossing_dil = cv2.dilate(crossing, np.ones((1, 7), np.uint8)).reshape(-1) > 0
        out[r0:r1 + 1, ~crossing_dil] = 0
        if r1 <= margin_y and r0 > 0:
            if float((out[:r0, :] > 0).sum()) / total_ink < 0.08:
                out[:r0, :] = 0
        elif r0 >= h - 1 - margin_y and r1 < h - 1:
            if float((out[r1 + 1:, :] > 0).sum()) / total_ink < 0.08:
                out[r1 + 1:, :] = 0

    # 3. Morphological pure straight line segment cleanup inside outer 20% strips
    v_len = max(18, int(round(0.62 * h)))
    h_len = max(18, int(round(0.62 * w)))
    v_lines = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    h_lines = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    mx = int(round(0.20 * w))
    my = int(round(0.20 * h))
    outer_v = np.zeros_like(out)
    outer_v[:, :mx] = v_lines[:, :mx]
    outer_v[:, w - mx:] = v_lines[:, w - mx:]
    outer_h = np.zeros_like(out)
    outer_h[:my, :] = h_lines[:my, :]
    outer_h[h - my:, :] = h_lines[h - my:, :]
    # Dilate slightly to erase anti-aliased edge of detected grid lines
    erase_mask = cv2.dilate(outer_v | outer_h, np.ones((3, 3), np.uint8), iterations=1)
    # Preserve pixels that belong to actual interior strokes crossing the border
    keep_v = cv2.dilate(cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))), np.ones((1, 1), np.uint8))
    keep_h = cv2.dilate(cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))), np.ones((1, 1), np.uint8))
    out[(outer_v > 0) & (keep_v == 0)] = 0
    out[(outer_h > 0) & (keep_h == 0)] = 0
    # Drop remaining thin specks created by erasing borders
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if num_l > 1:
        cleaned = np.zeros_like(out)
        keep = stats[:, cv2.CC_STAT_AREA] >= 20
        keep[0] = False
        cleaned[keep[labels]] = 255
        out = cleaned

    ys, xs = np.where(out > 0)
    if len(xs) == 0:
        return ink
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def preprocess_mask(img_gray: np.ndarray, is_cjk_glyph: bool) -> np.ndarray:
    """
    Input: black ink on white bg (with 4px margin).
    Output: binary mask (255 = ink, 0 = bg), slightly cleaned and stroke-weight balanced.
    """
    ink = (img_gray < 128).astype(np.uint8) * 255

    # Tight crop first
    ys, xs = np.where(ink > 0)
    if len(xs) == 0:
        return ink
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    if is_cjk_glyph:
        ink = strip_grid_borders(ink)

    # Add safe border before morphology/findContours
    pad = 6
    ink = cv2.copyMakeBorder(ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    # Upscale small bitmaps for smoother contours
    h, w = ink.shape
    target_min = 160
    if max(h, w) < target_min:
        scale = min(4.0, target_min / float(max(h, w)))
        ink = cv2.resize(ink, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
        ink = (ink > 127).astype(np.uint8) * 255
        ink = cv2.GaussianBlur(ink, (3, 3), 0)
        ink = (ink > 127).astype(np.uint8) * 255

    # Close tiny 1px pinholes
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    # Balance stroke weight slightly toward Noto Sans SC Regular
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    nz = dist[ink > 0]
    if len(nz) > 0:
        median_half_stroke = float(np.median(nz))
        ref_dim = max(1.0, max(ink.shape) - 2 * pad)
        ratio = (median_half_stroke * 2.0) / ref_dim
        target_ratio = 0.048 if is_cjk_glyph else 0.072
        if ratio < target_ratio:
            add_px = int(round((target_ratio - ratio) * ref_dim * 0.65))
            add_px = max(1, min(4, add_px))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * add_px + 1, 2 * add_px + 1))
            ink = cv2.dilate(ink, k, iterations=1)

    return ink


def compute_transform(ch: str, tight_w: float, tight_h: float, line_h: float, metrics: dict):
    upm = metrics["upm"]
    cap_h = metrics["cap_h"]
    x_h = metrics["x_h"]

    if is_cjk(ch):
        # Target box [80..920] x [-60..820] -> 840 x 880, centered at (500, 380)
        box_w, box_h = 840.0, 880.0
        scale = min(box_w / max(1.0, tight_w), box_h / max(1.0, tight_h))
        # Cap scale relative to line_h so short glyphs like 一 don't distort wildly
        max_scale = 880.0 / max(20.0, line_h * 0.72)
        scale = min(scale, max_scale)
        sw = tight_w * scale
        sh = tight_h * scale
        tx = 500.0 - sw * 0.5
        ty = 380.0 - sh * 0.5
        adv = upm
        lsb = int(round(tx))
        return scale, tx, ty, adv, lsb

    if is_latin_upper(ch) or is_digit(ch):
        target_h = float(cap_h)
        scale = target_h / max(1.0, tight_h)
        sw = tight_w * scale
        lsb = 55
        tx = float(lsb)
        ty = 0.0
        adv = int(round(sw + 110))
        return scale, tx, ty, adv, lsb

    if is_latin_lower(ch):
        if ch in "bdfhkl":
            y0, y1 = 0.0, 760.0
        elif ch == "t":
            y0, y1 = 0.0, 660.0
        elif ch == "i":
            y0, y1 = 0.0, 720.0
        elif ch in "gpqy":
            y0, y1 = -210.0, float(x_h)
        elif ch == "j":
            y0, y1 = -210.0, 720.0
        else:
            y0, y1 = 0.0, float(x_h)
        target_h = y1 - y0
        scale = target_h / max(1.0, tight_h)
        sw = tight_w * scale
        lsb = 45
        tx = float(lsb)
        ty = y0
        adv = int(round(sw + 90))
        return scale, tx, ty, adv, lsb

    # Punctuation
    if ch in "，。、；：！？（）":
        scale = min(760.0 / max(1.0, line_h), 500.0 / max(1.0, max(tight_w, tight_h)))
        sw = tight_w * scale
        sh = tight_h * scale
        if ch in "，。、":
            tx = 220.0
            ty = -40.0
        elif ch in "！？；：":
            tx = 500.0 - sw * 0.5
            ty = 0.0
        else:
            tx = 500.0 - sw * 0.5
            ty = 380.0 - sh * 0.5
        adv = upm
        return scale, tx, ty, adv, int(round(tx))

    # ASCII punctuation
    scale = float(cap_h) / max(20.0, line_h * 0.78)
    sw = tight_w * scale
    sh = tight_h * scale
    if ch in ".,":
        ty = -20.0 if ch == "," else 0.0
    elif ch in "-=+":
        ty = float(x_h) * 0.5 - sh * 0.5
    elif ch in "'\"" :
        ty = float(cap_h) - sh
    else:
        ty = 0.0
    lsb = 45
    tx = float(lsb)
    adv = int(round(sw + 90))
    return scale, tx, ty, adv, lsb


def contour_depth(hierarchy, idx: int) -> int:
    depth = 0
    parent = int(hierarchy[0][idx][3])
    while parent != -1:
        depth += 1
        parent = int(hierarchy[0][parent][3])
    return depth


def vectorize_glyph(img_gray: np.ndarray, ch: str, line_h_orig: float, orig_h: float, metrics: dict):
    mask = preprocess_mask(img_gray, is_cjk(ch))
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    mx0, mx1 = int(xs.min()), int(xs.max())
    my0, my1 = int(ys.min()), int(ys.max())
    tight_w = max(1.0, float(mx1 - mx0 + 1))
    tight_h = max(1.0, float(my1 - my0 + 1))

    # Rescale line_h proportionally if bitmap was upscaled
    scale_ratio = tight_h / max(1.0, float(orig_h))
    line_h_scaled = line_h_orig * scale_ratio

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return None

    scale, tx, ty, adv, lsb = compute_transform(ch, tight_w, tight_h, line_h_scaled, metrics)
    pen = TTGlyphPen(None)
    eps = max(1.0, 0.009 * max(tight_w, tight_h))
    emitted = 0

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 14.0:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=eps, closed=True)
        if len(approx) < 3:
            continue

        depth = contour_depth(hierarchy, i)
        is_hole = (depth % 2 == 1)

        # Convert Y-down pixel coords to Y-up font coords
        pts = []
        for p in approx.reshape(-1, 2):
            fx = (float(p[0]) - mx0) * scale + tx
            fy = (my1 - float(p[1])) * scale + ty
            pts.append((fx, fy))

        sa = signed_area(pts)
        if abs(sa) < 5.0:
            continue
        # TrueType: outer contours = CW (sa < 0), holes = CCW (sa > 0)
        if (not is_hole and sa > 0) or (is_hole and sa < 0):
            pts.reverse()

        add_smooth_contour(pen, pts, corner_deg=60.0)
        emitted += 1

    if emitted == 0:
        return None

    glyph = pen.glyph()
    glyph.recalcBounds(None)
    actual_lsb = int(glyph.xMin) if hasattr(glyph, "xMin") and glyph.xMin is not None else lsb
    # Shift slightly if xMin drifted negative for Latin/digits
    if not is_cjk(ch) and ch not in "，。、；：！？（）":
        adv = max(adv, int(glyph.xMax) + 45)
    return glyph, adv, actual_lsb


def update_name_table(tt: TTFont):
    name_table = tt["name"]
    entries = {
        0: "Copyright 2026 XiNuo-Sans Contributors. Based on Noto Sans SC / Source Han Sans (SIL OFL 1.1).",
        1: "XiNuo Sans",
        2: "Regular",
        3: "1.000;XINUO;XiNuoSans-Regular",
        4: "XiNuo Sans Regular",
        5: "Version 1.000",
        6: "XiNuoSans-Regular",
        13: "This Font Software is licensed under the SIL Open Font License, Version 1.1.",
        14: "https://openfontlicense.org",
        16: "XiNuo Sans",
        17: "Regular",
    }

    # Preserve existing platform/encoding combos we care about and ensure Windows en-US + zh-CN
    targets = [(3, 1, 0x409), (3, 1, 0x804)]
    # Clear old entries for those nameIDs on all platforms to avoid stale Noto names
    name_table.names = [r for r in name_table.names if r.nameID not in entries]
    for nid, val in entries.items():
        for plat, enc, lang in targets:
            name_table.setName(val, nid, plat, enc, lang)


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    if not BASE_FONT.exists():
        raise FileNotFoundError(f"Missing base font: {BASE_FONT}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"Loaded manifest with {len(manifest)} glyphs.")

    print(f"Loading and instancing {BASE_FONT} to wght=400 ...")
    vf = TTFont(str(BASE_FONT))
    tt = instantiateVariableFont(vf, {"wght": 400})

    upm = int(tt["head"].unitsPerEm)
    os2 = tt["OS/2"]
    hhea = tt["hhea"]
    metrics = {
        "upm": upm,
        "asc": int(os2.sTypoAscender),
        "desc": int(os2.sTypoDescender),
        "cap_h": int(getattr(os2, "sCapHeight", 733) or 733),
        "x_h": int(getattr(os2, "sxHeight", 543) or 543),
        "hhea_asc": int(hhea.ascent),
        "hhea_desc": int(hhea.descent),
    }
    print("Base metrics:", metrics)

    cmap = tt.getBestCmap()
    glyf = tt["glyf"]
    hmtx = tt["hmtx"]

    replaced = {"cjk": [], "latin_upper": [], "latin_lower": [], "digits": [], "punct": [], "skipped": []}

    for key, info in manifest.items():
        ch = info["char"]
        cp = info["codepoint"]
        if ch in EXCLUDE_CHARS or cp not in cmap:
            replaced["skipped"].append(ch)
            continue
        glyph_name = cmap[cp]
        img_path = GLYPHS_DIR / info["file"]
        if not img_path.exists():
            replaced["skipped"].append(ch)
            continue

        img_gray = imread_gray_unicode(img_path)
        res = vectorize_glyph(img_gray, ch, float(info["line_h"]), float(info["h"]), metrics)
        if res is None:
            replaced["skipped"].append(ch)
            continue

        glyph, adv, lsb = res
        glyf[glyph_name] = glyph
        hmtx[glyph_name] = (int(adv), int(lsb))

        if is_cjk(ch):
            replaced["cjk"].append(ch)
        elif is_latin_upper(ch):
            replaced["latin_upper"].append(ch)
        elif is_latin_lower(ch):
            replaced["latin_lower"].append(ch)
        elif is_digit(ch):
            replaced["digits"].append(ch)
        else:
            replaced["punct"].append(ch)

    # Remove DSIG table if present
    if "DSIG" in tt:
        del tt["DSIG"]

    update_name_table(tt)

    print(f"Saving {OUT_TTF} ...")
    tt.save(str(OUT_TTF))
    ttf_size_mb = OUT_TTF.stat().st_size / (1024 * 1024)
    print(f"Saved TTF: {OUT_TTF} ({ttf_size_mb:.2f} MB)")

    print(f"Saving {OUT_WOFF2} ...")
    tt.flavor = "woff2"
    tt.save(str(OUT_WOFF2))
    woff2_size_mb = OUT_WOFF2.stat().st_size / (1024 * 1024)
    print(f"Saved WOFF2: {OUT_WOFF2} ({woff2_size_mb:.2f} MB)")

    stats = {
        "family": "XiNuo Sans",
        "base_font": "NotoSansSC-VF.ttf (wght=400)",
        "ttf_size_mb": round(ttf_size_mb, 2),
        "woff2_size_mb": round(woff2_size_mb, 2),
        "counts": {
            "total_replaced": sum(len(replaced[k]) for k in ("cjk", "latin_upper", "latin_lower", "digits", "punct")),
            "cjk": len(replaced["cjk"]),
            "latin_upper": len(replaced["latin_upper"]),
            "latin_lower": len(replaced["latin_lower"]),
            "digits": len(replaced["digits"]),
            "punct": len(replaced["punct"]),
            "skipped": len(replaced["skipped"]),
        },
        "glyphs": {
            "latin_upper": "".join(sorted(replaced["latin_upper"])),
            "latin_lower": "".join(sorted(replaced["latin_lower"])),
            "digits": "".join(sorted(replaced["digits"])),
            "punct": "".join(sorted(replaced["punct"])),
            "cjk": "".join(replaced["cjk"]),
        },
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Glyph stats:", json.dumps(stats["counts"], indent=2))


if __name__ == "__main__":
    main()
