import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\AI\learn\DoraLearn\XiNuo-Sans")
OUTPUT_DIR = ROOT / "output"
TTF_PATH = OUTPUT_DIR / "XiNuo-Sans-Regular.ttf"
STATS_PATH = OUTPUT_DIR / "glyph_stats.json"
OUT_PNG = OUTPUT_DIR / "specimen.png"


def wrap_text(draw, text, font, max_w):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for ch in para:
            test = cur + ch
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] > max_w and cur:
                lines.append(cur)
                cur = ch
            else:
                cur = test
        if cur:
            lines.append(cur)
    return lines


def main():
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    counts = stats["counts"]
    cjk_chars = stats["glyphs"]["cjk"]
    latin_upper_set = set(stats["glyphs"]["latin_upper"])
    latin_lower_set = set(stats["glyphs"]["latin_lower"])
    digit_set = set(stats["glyphs"]["digits"])

    W = 1600
    H = 2200
    bg = (252, 251, 248)
    ink = (28, 30, 35)
    muted = (115, 120, 130)
    accent = (42, 92, 168)
    rule_col = (225, 222, 215)
    chip_bg = (242, 245, 250)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(str(TTF_PATH), 64)
    f_sub = ImageFont.truetype(str(TTF_PATH), 26)
    f_sec = ImageFont.truetype(str(TTF_PATH), 24)
    f_big = ImageFont.truetype(str(TTF_PATH), 46)
    f_body = ImageFont.truetype(str(TTF_PATH), 34)
    f_grid = ImageFont.truetype(str(TTF_PATH), 44)
    f_tiny = ImageFont.truetype(str(TTF_PATH), 18)

    y = 56
    pad = 72

    # Header
    draw.text((pad, y), "XiNuo Sans  希诺手写黑体", font=f_title, fill=ink)
    y += 88
    summary = (
        f"Based on Noto Sans SC (Regular)  |  "
        f"Replaced: {counts['total_replaced']} glyphs "
        f"(CJK: {counts['cjk']}, Upper: {counts['latin_upper']}/26, "
        f"Lower: {counts['latin_lower']}/26, Digits: {counts['digits']}/10, "
        f"Punct: {counts['punct']})"
    )
    draw.text((pad, y), summary, font=f_sub, fill=muted)
    y += 50
    draw.line((pad, y, W - pad, y), fill=accent, width=3)
    y += 34

    # Section 1: Latin & Digits
    draw.text((pad, y), "01  Latin Alphabet, Digits & Punctuation", font=f_sec, fill=accent)
    y += 42
    draw.text((pad, y), "ABCDEFGHIJKLMNOPQRSTUVWXYZ", font=f_big, fill=ink)
    y += 66
    draw.text((pad, y), "abcdefghijklmnopqrstuvwxyz", font=f_big, fill=ink)
    y += 66
    draw.text((pad, y), "0123456789   + - = . , ! ? : ; ( )", font=f_big, fill=ink)
    y += 68

    # Subtle coverage indicator for missing Latin/digits
    miss_u = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in latin_upper_set]
    miss_l = [c for c in "abcdefghijklmnopqrstuvwxyz" if c not in latin_lower_set]
    miss_d = [c for c in "0123456789" if c not in digit_set]
    miss_note = (
        f"Fallback to Noto Sans SC — Upper: {''.join(miss_u) or 'None'}  |  "
        f"Lower: {''.join(miss_l) or 'None'}  |  Digits: {''.join(miss_d) or 'None'}"
    )
    draw.text((pad, y), miss_note, font=f_tiny, fill=muted)
    y += 40
    draw.line((pad, y, W - pad, y), fill=rule_col, width=2)
    y += 30

    # Section 2: Sample English Sentences from notebook
    draw.text((pad, y), "02  English Sentences", font=f_sec, fill=accent)
    y += 42
    sentences = [
        "Which season do you like?  Winter. I can make a snowman.",
        "Fifteen students like summer. Twenty-five students like autumn.",
        "He is tall and strong. He has nice short hair too.",
    ]
    for s in sentences:
        draw.text((pad, y), s, font=f_body, fill=ink)
        y += 52
    y += 14
    draw.line((pad, y, W - pad, y), fill=rule_col, width=2)
    y += 30

    # Section 3: Replaced Handwritten CJK Grid
    sample_cjk = cjk_chars[:150]
    draw.text((pad, y), f"03  Handwritten Chinese Glyphs (showing {len(sample_cjk)} of {counts['cjk']})", font=f_sec, fill=accent)
    y += 44

    cols = 15
    cell_w = (W - 2 * pad) // cols
    cell_h = 84
    for idx, ch in enumerate(sample_cjk):
        r = idx // cols
        c = idx % cols
        cx = pad + c * cell_w
        cy = y + r * cell_h
        if cy + cell_h > H - 360:
            break
        draw.rectangle((cx + 3, cy + 3, cx + cell_w - 3, cy + cell_h - 3), fill=chip_bg, outline=rule_col, width=1)
        bb = draw.textbbox((0, 0), ch, font=f_grid)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        tx = cx + (cell_w - tw) / 2 - bb[0]
        ty = cy + (cell_h - 14 - th) / 2 - bb[1]
        draw.text((tx, ty), ch, font=f_grid, fill=ink)
        code_lbl = f"{ord(ch):04X}"
        cbb = draw.textbbox((0, 0), code_lbl, font=f_tiny)
        cw = cbb[2] - cbb[0]
        draw.text((cx + (cell_w - cw) / 2, cy + cell_h - 22), code_lbl, font=f_tiny, fill=muted)

    rows_drawn = (min(len(sample_cjk), cols * 10) + cols - 1) // cols
    y += rows_drawn * cell_h + 26
    draw.line((pad, y, W - pad, y), fill=rule_col, width=2)
    y += 30

    # Section 4: Mixed Chinese + English Paragraph
    draw.text((pad, y), "04  Mixed Chinese & English Text (Handwritten + Noto Sans SC Fallback)", font=f_sec, fill=accent)
    y += 44
    para = (
        "亲爱的爸妈：您们好！我好想与你们分享最近发生的趣事。"
        "今天的作业虽然不少，但是我的毽子两分钟踢了183个！"
        "2026年12月25日，春天、夏天、秋天、冬天，Which season do you like? "
        "I love XiNuo Sans! 希望这份字体温暖又清晰。"
    )
    for line in wrap_text(draw, para, f_body, W - 2 * pad):
        if y + 52 > H - 40:
            break
        draw.text((pad, y), line, font=f_body, fill=ink)
        y += 56

    # Trim extra bottom whitespace
    final_h = min(H, y + 60)
    img = img.crop((0, 0, W, final_h))
    img.save(str(OUT_PNG))
    print(f"Saved specimen sheet: {OUT_PNG} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
