# XiNuo Sans（希诺手写黑体）

A custom handwritten Chinese & English font derived from **Noto Sans SC / Source Han Sans (思源黑体 Regular)**, built by extracting, cleaning, verifying, and vectorizing real handwritten glyphs from notebook photos.

![XiNuo Sans Specimen](output/specimen.png)

## Highlights

- **Base Font**: `NotoSansSC-VF.ttf` (instanced at `wght=400`, Regular) under **SIL Open Font License 1.1**.
- **Handwritten Glyph Coverage (`v1.0.0`)**: **306** verified handwritten glyphs replaced into the base font:
  - **CJK (中文)**: **284** characters
  - **Latin Uppercase (`A–Z`)**: **4/26** (`BHIW`)
  - **Latin Lowercase (`a–z`)**: **13/26** (`bcdehkmoprstw`)
  - **Digits (`0–9`)**: **5/10** (`23578`)
  - **Punctuation**: Kept from Noto Sans SC for crisp alignment
- **Full Coverage Fallback**: All remaining characters seamlessly fall back to Noto Sans SC Regular — zero missing `□` glyphs.
- **Outputs**:
  - `output/XiNuo-Sans-Regular.ttf` (`10.12 MB`) — Desktop / Windows / macOS / Linux
  - `output/XiNuo-Sans-Regular.woff2` (`4.04 MB`) — Web (`@font-face`)
  - `output/specimen.png` — Visual specimen sheet
  - `output/glyph_stats.json` — Exact glyph coverage statistics

## Installation

### Windows
1. Download `output/XiNuo-Sans-Regular.ttf`.
2. Right-click the `.ttf` file and select **Install for all users** (or **Install**).
3. Select **XiNuo Sans** in Word, Photoshop, VS Code, or your browser.

### macOS
1. Download `output/XiNuo-Sans-Regular.ttf`.
2. Double-click it and click **Install Font** in Font Book.

### Web (CSS)
```css
@font-face {
  font-family: "XiNuo Sans";
  src: url("output/XiNuo-Sans-Regular.woff2") format("woff2"),
       url("output/XiNuo-Sans-Regular.ttf") format("truetype");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}
```

## Build Pipeline

Raw photos (`input/`) and intermediate crops (`work/`) are excluded via `.gitignore`.

```bash
# 1. Install dependencies
pip install fonttools brotli opencv-python-headless rapidocr-onnxruntime pillow numpy

# 2. Extract & OCR-verify handwritten glyphs from input/*.jpg
python scripts/extract_glyphs.py

# 3. Strip grid borders, vectorize contours, and build TTF/WOFF2
python scripts/build_font.py

# 4. Render specimen preview
python scripts/render_specimen.py
```

- [`scripts/extract_glyphs.py`](scripts/extract_glyphs.py): Auto-orientation, red teacher-mark suppression, green/gray ruling-line removal, line OCR, character segmentation, and batched single-glyph round-trip OCR verification.
- [`scripts/build_font.py`](scripts/build_font.py): Variables-to-static instancing (`wght=400`), outer grid-border stripping, contour vectorization with TrueType winding normalization and quadratic curve smoothing, metadata updates, and TTF/WOFF2 export.
- [`scripts/render_specimen.py`](scripts/render_specimen.py): Renders `output/specimen.png`.

## Known Notes & Roadmap

- In `v1.0.0`, a few CJK characters extracted from printed square-grid notebooks may retain faint dashed border remnants; future iterations (`v2.0`) can expand the dataset with blank-paper samples or apply few-shot style transfer (e.g., FontDiffuser / Zi2Zi) to generate a unified 3,500–6,763-character handwritten set.

## License & Attribution

This Font Software is licensed under the **SIL Open Font License, Version 1.1** — see [OFL.txt](OFL.txt).

- Original fallback glyphs: **Noto Sans SC / Source Han Sans** by Google & Adobe (SIL OFL 1.1).
- Custom handwritten glyphs & build scripts: Copyright © 2026 XiNuo-Sans Contributors.
