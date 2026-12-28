import os
import re
import json
import glob
import math
import unicodedata
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

ROOT = Path(r"C:\AI\learn\DoraLearn\XiNuo-Sans")
INPUT_DIR = ROOT / "input"
WORK_DIR = ROOT / "work"
GLYPHS_DIR = WORK_DIR / "glyphs"
ORIENT_CACHE = WORK_DIR / "orientations.json"
MANIFEST_PATH = WORK_DIR / "glyph_manifest.json"

WORK_DIR.mkdir(parents=True, exist_ok=True)
GLYPHS_DIR.mkdir(parents=True, exist_ok=True)

ROTATE_MAP = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

WIDE_SHORT_CJK = set("一二三亖口日工土十士川三王")
NARROW_ASCII = set("ilI1!.,:;'|()[]")
MEDIUM_NARROW_ASCII = set("fjrt")
WIDE_ASCII = set("mwMW")


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF


def is_latin_upper(ch: str) -> bool:
    return "A" <= ch <= "Z"


def is_latin_lower(ch: str) -> bool:
    return "a" <= ch <= "z"


def is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def is_supported_punct(ch: str) -> bool:
    return ch in ".,!?;:'\"-+=()，。！？；：、（）"


def rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    code = ROTATE_MAP.get(angle)
    if code is None:
        return img
    return cv2.rotate(img, code)


def resize_max_side(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img, 1.0
    scale = max_side / float(m)
    nw = int(round(w * scale))
    nh = int(round(h * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), scale


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray):
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def detect_orientation(ocr: RapidOCR, img_bgr: np.ndarray, filename: str, cache: dict) -> int:
    if filename in cache:
        return int(cache[filename])

    small, _ = resize_max_side(img_bgr, 1200)
    best_angle = 0
    best_score = -1.0
    for angle in (0, 90, 180, 270):
        rot = rotate_image(small, angle)
        res, _ = ocr(rot)
        score = 0.0
        if res:
            for item in res:
                txt = item[1] or ""
                conf = float(item[2])
                score += conf * len(txt.strip())
        if score > best_score:
            best_score = score
            best_angle = angle

    cache[filename] = best_angle
    return best_angle


def isolate_ink(img_bgr: np.ndarray):
    """
    Suppress red teacher marks and colored (red/pink/green/teal) grid lines.
    Returns (ink_bin [255=ink], norm_gray, red_mask [255=red]).
    """
    b, g, r = cv2.split(img_bgr)
    # max(R, G) stays bright for red ink AND green grid lines, while black/dark-blue ink stays dark
    ink_channel = np.maximum(r, g)

    # Red mask to reject teacher corrections overlapping characters
    r_i = r.astype(np.int16)
    g_i = g.astype(np.int16)
    b_i = b.astype(np.int16)
    red_mask = ((r_i - g_i > 30) & (r_i - b_i > 30)).astype(np.uint8) * 255
    red_mask = cv2.dilate(red_mask, np.ones((3, 3), np.uint8), iterations=1)

    # Fast local background estimation via downscaled morphological closing + blur
    h, w = ink_channel.shape
    ds = 4
    sh, sw = max(1, h // ds), max(1, w // ds)
    small = cv2.resize(ink_channel, (sw, sh), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    bg_small = cv2.GaussianBlur(bg_small, (11, 11), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Mask out green/teal and light colored printed grid lines
    green_grid = (g_i - r_i > 10) & (g > 85)
    colored_grid = (np.abs(g_i - r_i) > 14) & (np.minimum(r, g) > 100)
    grid_mask = green_grid | colored_grid

    norm = np.clip(ink_channel.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 255.0, 0, 255).astype(np.uint8)
    norm[grid_mask] = 255

    # Otsu threshold on normalized paper image, clamped so faint pencil stays crisp
    otsu_t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(165, min(225, int(otsu_t * 0.98)))
    ink_bin = (norm < t).astype(np.uint8) * 255

    # Remove tiny dust speckles (< 15 px area)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)
    cleaned = np.zeros_like(ink_bin)
    keep = stats[:, cv2.CC_STAT_AREA] >= 15
    keep[0] = False
    cleaned[keep[labels]] = 255
    return cleaned, norm, red_mask


def order_quad(pts: np.ndarray) -> np.ndarray:
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def extract_line_roi(norm_gray: np.ndarray, red_mask: np.ndarray, poly, pad_x_ratio=0.12, pad_y_ratio=0.28):
    quad = order_quad(poly)
    tl, tr, br, bl = quad
    w_top = np.linalg.norm(tr - tl)
    w_bot = np.linalg.norm(br - bl)
    h_left = np.linalg.norm(bl - tl)
    h_right = np.linalg.norm(br - tr)
    w = max(1.0, (w_top + w_bot) * 0.5)
    h = max(1.0, (h_left + h_right) * 0.5)

    # Reject vertical or degenerate boxes
    if h < 18 or w < 15 or h > w * 1.4:
        return None

    # Build unit vectors along line axes
    vx = ((tr - tl) / max(w_top, 1.0) + (br - bl) / max(w_bot, 1.0)) * 0.5
    vy = ((bl - tl) / max(h_left, 1.0) + (br - tr) / max(h_right, 1.0)) * 0.5

    px = min(40.0, h * pad_x_ratio)
    py = min(50.0, h * pad_y_ratio)

    src = np.array([
        tl - vx * px - vy * py,
        tr + vx * px - vy * py,
        br + vx * px + vy * py,
        bl - vx * px + vy * py,
    ], dtype=np.float32)

    out_w = int(round(w + 2 * px))
    out_h = int(round(h + 2 * py))
    if out_w < 20 or out_h < 20 or out_w > 6000 or out_h > 1000:
        return None

    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    roi_norm = cv2.warpPerspective(norm_gray, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=255)
    roi_red = cv2.warpPerspective(red_mask, M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0)

    # Erase horizontal ruling lines in grayscale via row-percentile background division
    if out_w > 2.2 * h:
        row_bg = np.percentile(roi_norm, 65, axis=1, keepdims=True)
        roi_clean = np.clip(roi_norm.astype(np.float32) / np.maximum(row_bg, 1.0) * 255.0, 0, 255).astype(np.uint8)
    else:
        roi_clean = roi_norm

    otsu_t, _ = cv2.threshold(roi_clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(145, min(215, int(otsu_t * 0.95)))
    roi_ink = (roi_clean < t).astype(np.uint8) * 255

    # Remove tiny dust speckles (< 10 px area) inside ROI
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_ink, connectivity=8)
    if num_labels > 1:
        cleaned = np.zeros_like(roi_ink)
        keep = stats[:, cv2.CC_STAT_AREA] >= 10
        keep[0] = False
        cleaned[keep[labels]] = 255
        roi_ink = cleaned

    roi_ink = suppress_horizontal_lines(roi_ink)
    return roi_ink, roi_red, h


def suppress_horizontal_lines(roi_ink: np.ndarray) -> np.ndarray:
    """
    Erase faint/thin horizontal ruling lines spanning across the ROI while preserving
    stroke junctions (where ink extends vertically beyond +/- 2px).
    """
    h, w = roi_ink.shape
    if w < 100 or h < 20:
        return roi_ink
    out = roi_ink.copy()
    row_cov = (roi_ink > 0).mean(axis=1)
    line_rows = np.where(row_cov > 0.48)[0]
    if len(line_rows) == 0:
        return out

    # Group adjacent line rows into bands
    bands = []
    start = int(line_rows[0])
    prev = start
    for r in line_rows[1:]:
        r = int(r)
        if r <= prev + 1:
            prev = r
        else:
            bands.append((start, prev))
            start = r
            prev = r
    bands.append((start, prev))

    for r0, r1 in bands:
        thickness = r1 - r0 + 1
        if thickness > 14:
            continue
        above_idx = max(0, r0 - 3)
        below_idx = min(h - 1, r1 + 3)
        above = roi_ink[above_idx:max(above_idx + 1, r0 - 1), :] > 0
        below = roi_ink[min(h - 1, r1 + 2):min(h, r1 + 4), :] > 0
        has_above = above.any(axis=0)
        has_below = below.any(axis=0)
        # Keep pixels that are part of a crossing vertical/diagonal stroke
        crossing = has_above | has_below
        # Slight horizontal dilation of crossing mask so stroke edges remain smooth
        crossing_u8 = crossing.astype(np.uint8).reshape(1, -1)
        crossing_dil = cv2.dilate(crossing_u8, np.ones((1, 5), np.uint8)).reshape(-1) > 0
        erase_cols = ~crossing_dil
        out[r0:r1 + 1, erase_cols] = 0
    return out


def char_weight(ch: str) -> float:
    if is_cjk(ch):
        return 1.0
    if ch == " ":
        return 0.45
    if ch in "，。！？；：、（）":
        return 0.55
    if ch in NARROW_ASCII:
        return 0.30
    if ch in MEDIUM_NARROW_ASCII:
        return 0.42
    if ch in WIDE_ASCII:
        return 0.80
    if is_latin_upper(ch):
        return 0.65
    if is_latin_lower(ch) or is_digit(ch):
        return 0.55
    return 0.50


def tight_crop(bin_img: np.ndarray, red_img: np.ndarray, x0: int, x1: int, y0: int = 0, y1: int = None):
    if y1 is None:
        y1 = bin_img.shape[0]
    x0 = max(0, int(x0))
    x1 = min(bin_img.shape[1], int(x1))
    y0 = max(0, int(y0))
    y1 = min(bin_img.shape[0], int(y1))
    if x1 <= x0 or y1 <= y0:
        return None
    sub = bin_img[y0:y1, x0:x1]
    sub_red = red_img[y0:y1, x0:x1]
    ys, xs = np.where(sub > 0)
    if len(xs) == 0:
        return None
    tx0, tx1 = int(xs.min()), int(xs.max()) + 1
    ty0, ty1 = int(ys.min()), int(ys.max()) + 1
    crop = sub[ty0:ty1, tx0:tx1].copy()
    crop_red = sub_red[ty0:ty1, tx0:tx1]
    red_frac = float((crop_red > 0).sum()) / max(1.0, float((crop > 0).sum()))
    edge_touch = (y0 + ty0 <= 1) or (y0 + ty1 >= bin_img.shape[0] - 1)
    return crop, red_frac, edge_touch, (x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1)


def get_components(roi_ink: np.ndarray, min_area: int = 10):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_ink, connectivity=8)
    comps = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        comps.append((x, y, x + w, y + h, area, i))
    comps.sort(key=lambda c: c[0])
    return comps, labels


def merge_x_intervals(comps, gap_thresh: float):
    if not comps:
        return []
    intervals = [[c[0], c[2], c[1], c[3], c[4]] for c in comps]
    intervals.sort(key=lambda iv: iv[0])
    merged = [intervals[0]]
    for iv in intervals[1:]:
        prev = merged[-1]
        if iv[0] <= prev[1] + gap_thresh:
            prev[1] = max(prev[1], iv[1])
            prev[2] = min(prev[2], iv[2])
            prev[3] = max(prev[3], iv[3])
            prev[4] += iv[4]
        else:
            merged.append(iv)
    return merged


def merge_vertically_aligned(comps, line_h: float):
    """
    Merge connected components belonging to the same Latin letter / digit / symbol
    (e.g., dot of i/j, two bars of =, two dots of :, broken tiny strokes stacked vertically).
    """
    if not comps:
        return []
    # Work with bounding boxes
    boxes = [[c[0], c[1], c[2], c[3], c[4]] for c in comps]
    boxes.sort(key=lambda b: b[0])
    changed = True
    while changed:
        changed = False
        new_boxes = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            bx0, by0, bx1, by1, ba = boxes[i]
            bw = bx1 - bx0
            bh = by1 - by0
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                ox0, oy0, ox1, oy1, oa = boxes[j]
                ow = ox1 - ox0
                oh = oy1 - oy0
                overlap_x = min(bx1, ox1) - max(bx0, ox0)
                min_w = max(1.0, min(bw, ow))
                # Merge if strong horizontal overlap, or one is a small dot/bar vertically above/below the other
                cx_dist = abs((bx0 + bx1) * 0.5 - (ox0 + ox1) * 0.5)
                is_small_i = (bh < 0.30 * line_h and bw < 0.35 * line_h)
                is_small_j = (oh < 0.30 * line_h and ow < 0.35 * line_h)
                if overlap_x > 0.28 * min_w and (max(by1, oy1) - min(by0, oy0)) < 1.35 * line_h:
                    bx0, by0 = min(bx0, ox0), min(by0, oy0)
                    bx1, by1 = max(bx1, ox1), max(by1, oy1)
                    bw, bh = bx1 - bx0, by1 - by0
                    ba += oa
                    used[j] = True
                    changed = True
                elif (is_small_i or is_small_j) and cx_dist < 0.22 * line_h and (max(by1, oy1) - min(by0, oy0)) < 1.15 * line_h:
                    bx0, by0 = min(bx0, ox0), min(by0, oy0)
                    bx1, by1 = max(bx1, ox1), max(by1, oy1)
                    bw, bh = bx1 - bx0, by1 - by0
                    ba += oa
                    used[j] = True
                    changed = True
            new_boxes.append([bx0, by0, bx1, by1, ba])
        boxes = sorted(new_boxes, key=lambda b: b[0])
    return boxes


def strip_border_lines(crop: np.ndarray):
    """
    Strip contiguous straight border lines (width <= 8px) along outer edges of a CJK crop.
    Returns (cleaned_crop, had_border).
    """
    out = crop.copy()
    had_border = False
    h, w = out.shape
    if h < 12 or w < 12:
        return out, False

    # Left edge (up to 8px)
    strip_w = min(8, w // 4)
    for x in range(strip_w):
        if float((out[:, x] > 0).mean()) > 0.72:
            out[:, x] = 0
            had_border = True
        else:
            break
    # Right edge (up to 8px)
    for x in range(w - 1, max(w - 1 - strip_w, -1), -1):
        if float((out[:, x] > 0).mean()) > 0.72:
            out[:, x] = 0
            had_border = True
        else:
            break
    # Top edge (up to 8px)
    strip_h = min(8, h // 4)
    for y in range(strip_h):
        if float((out[y, :] > 0).mean()) > 0.72:
            out[y, :] = 0
            had_border = True
        else:
            break
    # Bottom edge (up to 8px)
    for y in range(h - 1, max(h - 1 - strip_h, -1), -1):
        if float((out[y, :] > 0).mean()) > 0.72:
            out[y, :] = 0
            had_border = True
        else:
            break

    if had_border:
        ys, xs = np.where(out > 0)
        if len(xs) == 0:
            return None, True
        out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
    return out, had_border


def segment_cjk_line(roi_ink, roi_red, text: str, conf: float, line_h: float, filename: str, candidates: dict):
    clean_text = text.strip()
    chars = [ch for ch in clean_text if ch != " "]
    n = len(chars)
    if n == 0:
        return

    # Find foreground x-span
    col_sum = (roi_ink > 0).sum(axis=0)
    nz = np.where(col_sum > 0)[0]
    if len(nz) < 10:
        return
    xmin, xmax = int(nz[0]), int(nz[-1]) + 1
    total_w = xmax - xmin
    if total_w < n * line_h * 0.25:
        return

    # Cluster components slightly to find natural glyph boundaries
    comps, _ = get_components(roi_ink, min_area=12)
    if not comps:
        return
    # Compute expected char widths using normalized weights
    weights = np.array([char_weight(ch) for ch in clean_text], dtype=np.float32)
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return

    # Use DP to place split points for non-space chars using expected positions + valley cost
    norm_col = col_sum.astype(np.float32) / max(1.0, float(col_sum.max()))
    exp_cuts = [xmin]
    acc = 0.0
    for ch in clean_text:
        acc += char_weight(ch)
        exp_cuts.append(xmin + total_w * (acc / total_weight))

    # For each internal boundary, search a small window around expected cut for lowest ink density
    cuts = [xmin]
    for i in range(1, len(clean_text)):
        ec = exp_cuts[i]
        win = max(6, int(0.28 * line_h))
        lo = max(cuts[-1] + 5, int(round(ec - win)))
        hi = min(xmax - 5, int(round(ec + win)))
        if lo >= hi:
            cuts.append(int(round(ec)))
            continue
        # Penalize distance from expected cut lightly, ink density heavily
        best_x = lo
        best_cost = 1e9
        for x in range(lo, hi + 1):
            ink_cost = float(norm_col[x]) * 4.0
            dist_cost = abs(x - ec) / max(1.0, line_h) * 1.2
            cost = ink_cost + dist_cost
            if cost < best_cost:
                best_cost = cost
                best_x = x
        cuts.append(best_x)
    cuts.append(xmax)

    # Also compute overall aspect plausibility of line
    unit_w = total_w / total_weight
    if unit_w < 0.35 * line_h or unit_w > 1.85 * line_h:
        return

    for i, ch in enumerate(clean_text):
        if not is_cjk(ch):
            continue
        cx0, cx1 = cuts[i], cuts[i + 1]
        res = tight_crop(roi_ink, roi_red, cx0, cx1)
        if res is None:
            continue
        crop, red_frac, edge_touch, _ = res
        crop, had_border = strip_border_lines(crop)
        if crop is None:
            continue
        ch_h, ch_w = crop.shape
        if max(ch_w, ch_h) < 35:
            continue
        if red_frac > 0.10:
            continue
        density = float((crop > 0).mean())
        if density < 0.04 or density > 0.56:
            continue
        ar = ch_w / float(ch_h)
        if ch in WIDE_SHORT_CJK:
            if ar < 0.25 or ar > 5.0:
                continue
        else:
            if ar < 0.30 or ar > 2.2:
                continue
        # Prefer crops close to square, high conf, zero red, decent resolution, no edge clip, no grid border
        ar_penalty = 0.0 if ch in WIDE_SHORT_CJK else abs(math.log(max(0.2, ar))) * 0.25
        res_bonus = min(1.0, max(ch_w, ch_h) / 90.0) * 0.25
        score = conf - red_frac * 2.0 - ar_penalty - (0.35 if edge_touch else 0.0) - (0.45 if had_border else 0.0) + res_bonus
        # Penalize cuts with heavy ink right on the cut boundary
        b_ink = (float(norm_col[min(len(norm_col)-1, cx0)]) + float(norm_col[min(len(norm_col)-1, cx1)])) * 0.5
        if b_ink > 0.28:
            score -= 0.45

        candidates[ch].append({
            "crop": crop,
            "score": float(score),
            "conf": float(conf),
            "line_h": float(line_h),
            "source": filename,
            "had_border": had_border,
        })


def check_latin_aspect(ch: str, w: int, h: int) -> bool:
    if h < 10 or w < 3:
        return False
    ar = w / float(h)
    if ch == "1":
        return h >= 30 and 0.08 <= ar <= 0.65
    if ch in "0O":
        return 0.35 <= ar <= 1.15
    if ch in "ilI|!":
        return 0.05 <= ar <= 0.68
    if ch in "mwMW":
        return 0.55 <= ar <= 2.2
    if ch in "fjrt":
        return 0.18 <= ar <= 1.10
    if is_latin_lower(ch):
        return 0.30 <= ar <= 1.45
    return 0.25 <= ar <= 1.45


def segment_latin_line(roi_ink, roi_red, text: str, conf: float, line_h: float, filename: str, candidates: dict):
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        return

    comps, _ = get_components(roi_ink, min_area=10)
    if not comps:
        return
    boxes = merge_vertically_aligned(comps, line_h)
    if not boxes:
        return

    # Group boxes into words using the largest horizontal gaps
    num_words = len(words)
    if num_words == 1:
        word_groups = [boxes]
    else:
        gaps = []
        for i in range(len(boxes) - 1):
            gap = boxes[i + 1][0] - boxes[i][2]
            gaps.append((gap, i))
        gaps_sorted = sorted(gaps, key=lambda x: x[0], reverse=True)
        # Need at least num_words - 1 positive gaps
        if len(gaps_sorted) < num_words - 1:
            return
        split_indices = sorted([idx for _, idx in gaps_sorted[:num_words - 1]])
        word_groups = []
        prev = 0
        for si in split_indices:
            word_groups.append(boxes[prev:si + 1])
            prev = si + 1
        word_groups.append(boxes[prev:])

    for word, grp in zip(words, word_groups):
        # Skip tokens containing CJK (handled by segment_cjk_line)
        if any(is_cjk(c) for c in word):
            continue
        # Valley-split widest box at most once (len(grp) == len(word) - 1)
        grp = [list(b) for b in grp]
        was_split = False
        if len(grp) == len(word) - 1:
            widest_idx = max(range(len(grp)), key=lambda idx: grp[idx][2] - grp[idx][0])
            bx0, by0, bx1, by1, ba = grp[widest_idx]
            bw = bx1 - bx0
            if bw >= 16:
                s_lo = bx0 + int(round(0.25 * bw))
                s_hi = bx0 + int(round(0.75 * bw))
                if s_hi > s_lo:
                    proj = (roi_ink[by0:by1, s_lo:s_hi] > 0).sum(axis=0)
                    split_x = s_lo + int(np.argmin(proj))
                    if split_x > bx0 + 2 and split_x < bx1 - 2:
                        left_box = [bx0, by0, split_x, by1, ba // 2]
                        right_box = [split_x, by0, bx1, by1, ba - ba // 2]
                        grp = grp[:widest_idx] + [left_box, right_box] + grp[widest_idx + 1:]
                        was_split = True

        if len(grp) != len(word):
            continue
        for ch, box in zip(word, grp):
            if not (is_latin_upper(ch) or is_latin_lower(ch) or is_digit(ch)):
                continue
            bx0, by0, bx1, by1, _ = box
            res = tight_crop(roi_ink, roi_red, bx0, bx1, by0, by1)
            if res is None:
                continue
            crop, red_frac, edge_touch, _ = res
            ch_h, ch_w = crop.shape
            if red_frac > 0.12 or ch_h < 22:
                continue
            density = float((crop > 0).mean())
            if density < 0.04 or density > 0.72:
                continue
            if not check_latin_aspect(ch, ch_w, ch_h):
                continue
            res_bonus = min(1.0, ch_h / 70.0) * 0.2
            score = conf - red_frac * 2.0 - (0.30 if edge_touch else 0.0) - (0.25 if was_split else 0.0) + res_bonus
            candidates[ch].append({
                "crop": crop,
                "score": float(score),
                "conf": float(conf),
                "line_h": float(line_h),
                "source": filename,
                "was_split": was_split,
            })


def make_rec_strip(crop_ink: np.ndarray) -> np.ndarray:
    """Black ink on white BGR strip (wider right padding so CRNN single-char rec works reliably)."""
    inv = 255 - crop_ink
    h, w = inv.shape
    pad_y = max(12, int(round(h * 0.22)))
    pad_l = max(12, int(round(h * 0.22)))
    pad_r = max(int(round((h + 2 * pad_y) * 1.6)), 80)
    padded = cv2.copyMakeBorder(inv, pad_y, pad_y, pad_l, pad_r, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def batch_recognize(ocr: RapidOCR, crops: list, batch_size: int = 32):
    results = []
    for i in range(0, len(crops), batch_size):
        batch = [make_rec_strip(c) for c in crops[i:i + batch_size]]
        rec_res, _ = ocr.text_recognizer(batch)
        if not rec_res:
            results.extend([("", 0.0)] * len(batch))
        else:
            for item in rec_res:
                raw = (item[0] if isinstance(item[0], str) else "").strip()
                norm_txt = unicodedata.normalize("NFKC", raw).strip()
                conf = float(item[1]) if len(item) > 1 else 0.0
                results.append((norm_txt, conf))
    return results


def verify_candidates(ocr: RapidOCR, candidates: dict):
    verified = {}
    stats = {
        "cjk_tested": 0, "cjk_passed": 0,
        "latin_tested": 0, "latin_passed": 0,
        "digit_tested": 0, "digit_passed": 0,
        "punct_kept": 0,
    }

    # Prepare flattened batch for OCR verification
    job_items = []  # (ch, cand_idx, cand_dict)
    sorted_chars = sorted(candidates.keys(), key=lambda c: ord(c))
    top_map = {}
    for ch in sorted_chars:
        cands = sorted(candidates[ch], key=lambda d: d["score"], reverse=True)[:8]
        top_map[ch] = cands
        if is_cjk(ch) or is_latin_upper(ch) or is_latin_lower(ch) or is_digit(ch):
            for ci, cand in enumerate(cands):
                job_items.append((ch, ci, cand))

    print(f"Running batched single-glyph OCR verification on {len(job_items)} candidate crops...")
    rec_out = batch_recognize(ocr, [x[2]["crop"] for x in job_items], batch_size=32)

    rec_by_char = defaultdict(dict)
    for (ch, ci, _), (txt, rconf) in zip(job_items, rec_out):
        rec_by_char[ch][ci] = (txt, rconf)

    for ch in sorted_chars:
        cands = top_map[ch]
        chosen = None

        if is_cjk(ch):
            stats["cjk_tested"] += 1
            for ci, cand in enumerate(cands):
                txt, rconf = rec_by_char[ch].get(ci, ("", 0.0))
                if txt == ch and rconf >= 0.16:
                    cand["verify_conf"] = rconf
                    chosen = cand
                    stats["cjk_passed"] += 1
                    break
            # Special case: '一' often returns empty in CRNN single-char rec
            if chosen is None and ch == "一" and cands:
                top = cands[0]
                th, tw = top["crop"].shape
                if top["conf"] >= 0.85 and tw >= th * 2.8:
                    top["verify_conf"] = top["conf"]
                    chosen = top
                    stats["cjk_passed"] += 1
        elif is_latin_upper(ch) or is_latin_lower(ch):
            stats["latin_tested"] += 1
            same_shape = ch in "cCoOsSvVwWxXzZ"
            for ci, cand in enumerate(cands):
                txt, rconf = rec_by_char[ch].get(ci, ("", 0.0))
                was_split = cand.get("was_split", False)
                if was_split:
                    if txt == ch and rconf >= 0.35:
                        cand["verify_conf"] = rconf
                        chosen = cand
                        break
                else:
                    if txt == ch and rconf >= 0.22:
                        cand["verify_conf"] = rconf
                        chosen = cand
                        break
                    if same_shape and txt.lower() == ch.lower() and rconf >= 0.28:
                        cand["verify_conf"] = rconf
                        chosen = cand
                        break
            if chosen is not None:
                stats["latin_passed"] += 1
        elif is_digit(ch):
            stats["digit_tested"] += 1
            for ci, cand in enumerate(cands):
                txt, rconf = rec_by_char[ch].get(ci, ("", 0.0))
                min_conf = 0.35 if cand.get("was_split", False) else 0.22
                if txt == ch and rconf >= min_conf:
                    cand["verify_conf"] = rconf
                    chosen = cand
                    stats["digit_passed"] += 1
                    break
        else:
            # Skip punctuation so Noto Sans SC provides clean aligned punctuation
            continue

        if chosen is not None:
            verified[ch] = chosen

    return verified, stats


def main():
    files = sorted(glob.glob(str(INPUT_DIR / "*.jpg")))
    print(f"Found {len(files)} input photos.")
    if not files:
        raise RuntimeError("No JPG files found in input/")

    ocr = RapidOCR()

    if ORIENT_CACHE.exists():
        orient_cache = json.loads(ORIENT_CACHE.read_text(encoding="utf-8"))
    else:
        orient_cache = {}

    candidates = defaultdict(list)

    for idx, fpath_str in enumerate(files, 1):
        fpath = Path(fpath_str)
        img_bgr = imread_unicode(fpath)
        angle = detect_orientation(ocr, img_bgr, fpath.name, orient_cache)
        if idx % 5 == 0 or idx == len(files):
            ORIENT_CACHE.write_text(json.dumps(orient_cache, indent=2, ensure_ascii=False), encoding="utf-8")

        oriented = rotate_image(img_bgr, angle)
        _, norm_gray, red_mask = isolate_ink(oriented)

        ocr_img, scale = resize_max_side(oriented, 2400)
        res, _ = ocr(ocr_img)
        if not res:
            print(f"[{idx:02d}/{len(files)}] {fpath.name} (rot={angle}°): 0 lines")
            continue

        kept_lines = 0
        for item in res:
            poly_scaled, text, conf = item[0], (item[1] or "").strip(), float(item[2])
            if conf < 0.55 or not text:
                continue
            poly = np.array(poly_scaled, dtype=np.float32) / scale
            roi_res = extract_line_roi(norm_gray, red_mask, poly)
            if roi_res is None:
                continue
            roi_ink, roi_red, line_h = roi_res
            kept_lines += 1

            has_cjk = any(is_cjk(c) for c in text)
            ascii_alnum = sum(1 for c in text if is_latin_upper(c) or is_latin_lower(c) or is_digit(c))
            if has_cjk:
                segment_cjk_line(roi_ink, roi_red, text, conf, line_h, fpath.name, candidates)
                if ascii_alnum >= 3:
                    segment_latin_line(roi_ink, roi_red, text, conf, line_h, fpath.name, candidates)
            else:
                segment_latin_line(roi_ink, roi_red, text, conf, line_h, fpath.name, candidates)

        print(f"[{idx:02d}/{len(files)}] {fpath.name} (rot={angle}°): {kept_lines} lines | unique chars so far: {len(candidates)}")

    ORIENT_CACHE.write_text(json.dumps(orient_cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal unique candidate characters before verification: {len(candidates)}")

    verified, vstats = verify_candidates(ocr, candidates)
    print("Verification stats:", json.dumps(vstats, indent=2))

    # Clear old glyph PNGs
    for old in GLYPHS_DIR.glob("U+*.png"):
        old.unlink()

    manifest = {}
    for ch, info in sorted(verified.items(), key=lambda kv: ord(kv[0])):
        cp = ord(ch)
        out_name = f"U+{cp:04X}.png"
        out_path = GLYPHS_DIR / out_name
        # Save as black ink on white background with 4px margin for easy visual inspection
        crop_inv = 255 - info["crop"]
        crop_vis = cv2.copyMakeBorder(crop_inv, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        imwrite_unicode(out_path, crop_vis)
        h, w = info["crop"].shape
        manifest[f"U+{cp:04X}"] = {
            "char": ch,
            "codepoint": cp,
            "file": out_name,
            "w": int(w),
            "h": int(h),
            "line_h": round(info["line_h"], 2),
            "conf": round(info["conf"], 4),
            "verify_conf": round(info.get("verify_conf", info["conf"]), 4),
            "score": round(info["score"], 4),
            "source": info["source"],
        }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(manifest)} verified glyphs to {GLYPHS_DIR}")
    cjk_cnt = sum(1 for v in manifest.values() if is_cjk(v["char"]))
    lat_u = sorted([v["char"] for v in manifest.values() if is_latin_upper(v["char"])])
    lat_l = sorted([v["char"] for v in manifest.values() if is_latin_lower(v["char"])])
    digs = sorted([v["char"] for v in manifest.values() if is_digit(v["char"])])
    print(f"  CJK: {cjk_cnt}")
    print(f"  Upper ({len(lat_u)}/26): {''.join(lat_u)}")
    print(f"  Lower ({len(lat_l)}/26): {''.join(lat_l)}")
    print(f"  Digits ({len(digs)}/10): {''.join(digs)}")


if __name__ == "__main__":
    main()
