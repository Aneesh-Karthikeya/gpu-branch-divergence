"""'Your image' tab: upload a picture and apply the project's classify / warp / adaptive logic to it.

The rules mirror src/cuda/main.cu exactly:
  category()        red if r>=g and r>=b, else green if g>=r and g>=b, else blue (ties: R, then G, then B)
  transform_pixel() work = 0: dominant channel + 20 (saturating at 255), other two channels * 9 / 10
  warps             32 consecutive pixels in row-major order (as direct_kernel schedules them)
  adaptive rule     choose sort-then-batch iff (paths_per_warp - 1) * work > T
"""
import math

import numpy as np
import pandas as pd
from PIL import Image

WARP = 32
NAMES = ["red", "green", "blue"]
# Vivid solid colours for the category map (matching the presentation screenshots)
PALETTE = np.array([[220, 60, 60], [60, 170, 80], [60, 110, 220]], dtype=np.uint8)


def categories(rgb: np.ndarray) -> np.ndarray:
    """Classify every pixel by dominant RGB channel.

    Formula (from main.cu category()):
      if R >= G and R >= B  →  category 0  (Red-dominant)
      elif G >= R and G >= B  →  category 1  (Green-dominant)
      else                   →  category 2  (Blue-dominant)

    Ties are broken deterministically: Red > Green > Blue.
    """
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return np.where((r >= g) & (r >= b), 0, np.where((g >= r) & (g >= b), 1, 2)).astype(np.uint8)


def transform(rgb: np.ndarray, cat: np.ndarray) -> np.ndarray:
    """The work = 0 filter from transform_pixel(). (work > 0 only adds a 0/1 dither, invisible to the eye.)

    Formula (from main.cu):
      Dominant channel:  min(channel + 20, 255)   (boost & saturate)
      Other channels:    channel * 9 // 10        (dampen by 10%)
    """
    x = rgb.astype(np.int32)
    out = x * 9 // 10
    for c in range(3):
        m = cat == c
        out[..., c][m] = np.minimum(x[..., c][m] + 20, 255)
    return out.astype(np.uint8)


def warp_paths(flat_cat: np.ndarray) -> np.ndarray:
    """Distinct categories (= branch paths executed) in each full 32-pixel warp."""
    n = len(flat_cat) // WARP * WARP
    w = flat_cat[:n].reshape(-1, WARP)
    return sum((w == c).any(axis=1).astype(np.int32) for c in range(3))


def entropy(flat_cat: np.ndarray) -> float:
    p = np.bincount(flat_cat, minlength=3) / len(flat_cat)
    return -sum(x * math.log2(x) for x in p if x > 0) / math.log2(3)


def analyse(rgb: np.ndarray) -> dict:
    cat = categories(rgb)
    flat = cat.ravel()
    paths = warp_paths(flat)
    sorted_flat = np.sort(flat, kind="stable")
    sorted_paths = warp_paths(sorted_flat)
    return {
        "cat": cat,
        "sorted_cat": sorted_flat.reshape(cat.shape),
        "counts": np.bincount(flat, minlength=3),
        "entropy": entropy(flat),
        "warps": len(paths),
        "mixed": float((paths > 1).mean()) if len(paths) else 0.0,
        "P": float(paths.mean()) if len(paths) else 1.0,
        "P_sorted": float(sorted_paths.mean()) if len(sorted_paths) else 1.0,
        "paths_total": int(paths.sum()),
        "sorted_paths_total": int(sorted_paths.sum()),
    }


def decision_table(a: dict, threshold: float, works=(0, 16, 64, 256)) -> pd.DataFrame:
    rows = []
    for w in works:
        score = (a["P"] - 1.0) * w
        direct = a["paths_total"] * w
        batch = a["sorted_paths_total"] * w
        rows.append({"work W": w, "(P - 1) × W": round(score, 1), "adaptive choice": "batch" if score > threshold else "direct",
                     "direct branch work (paths × W)": direct, "batch branch work (paths × W)": batch,
                     "work saved by sorting": f"{direct / batch:.2f}×" if batch else "-"})
    return pd.DataFrame(rows)


def patch_table(rgb: np.ndarray, cat: np.ndarray, y: int, x: int, size: int = 5) -> pd.DataFrame:
    rows = []
    for i in range(y, min(y + size, rgb.shape[0])):
        row = {"row": i}
        for j in range(x, min(x + size, rgb.shape[1])):
            r, g, b = (int(v) for v in rgb[i, j])
            row[f"col {j}"] = f"({r},{g},{b}) {'RGB'[cat[i, j]]}"
        row["paths"] = len(set(cat[i, x:x + size].tolist()))
        rows.append(row)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Colour-coded pixel detail table (shows exact R,G,B with category highlight)
# ═══════════════════════════════════════════════════════════════════════════════

def pixel_detail_html(rgb: np.ndarray, cat: np.ndarray, start: int, count: int = 10) -> str:
    """HTML table showing individual pixel RGB values and their category for a row of pixels."""
    h, w = rgb.shape[:2]
    flat_rgb = rgb.reshape(-1, 3)
    flat_cat = cat.ravel()
    colors = ["#dc3c3c", "#3caa50", "#3c6edc"]
    labels = ["R", "G", "B"]
    rows_html = ""
    end = min(start + count, len(flat_rgb))
    for i in range(start, end):
        r, g, b = int(flat_rgb[i, 0]), int(flat_rgb[i, 1]), int(flat_rgb[i, 2])
        c = int(flat_cat[i])
        bg = colors[c]
        px_y, px_x = divmod(i, w)
        rows_html += (f'<tr><td>{i}</td><td>({px_y},{px_x})</td>'
                      f'<td style="text-align:center">{r}</td>'
                      f'<td style="text-align:center">{g}</td>'
                      f'<td style="text-align:center">{b}</td>'
                      f'<td style="background:{bg};color:white;text-align:center;font-weight:bold">'
                      f'{labels[c]}-dominant</td></tr>')
    return (f'<table style="border-collapse:collapse;font-size:13px">'
            f'<tr><th style="padding:4px 8px">Pixel #</th><th>Pos (y,x)</th>'
            f'<th style="color:#c00">R</th><th style="color:#0a0">G</th><th style="color:#00c">B</th>'
            f'<th>Category</th></tr>{rows_html}</table>')


# ═══════════════════════════════════════════════════════════════════════════════
# Main render
# ═══════════════════════════════════════════════════════════════════════════════

def render(st, threshold: float | None) -> None:
    T = float(threshold) if threshold is not None else 58.0

    st.markdown("""
### 🎨 Live RGB Classification & Divergence Analysis

Upload **any image** and watch the GPU branch-divergence classification happen in real time.

**Classification formula** (from `main.cu`):
```
if R ≥ G  and  R ≥ B   →  Category 0  (Red-dominant)    →  boost R by +20, dampen G & B by ×0.9
if G ≥ R  and  G ≥ B   →  Category 1  (Green-dominant)  →  boost G by +20, dampen R & B by ×0.9
else                    →  Category 2  (Blue-dominant)   →  boost B by +20, dampen R & B by ×0.9
```
Ties broken: **Red > Green > Blue**. Adaptive rule: choose sort-then-batch iff **(P − 1) × W > T** (T = """ + f"{T:g}" + """).
""")

    up = st.file_uploader("🖼️  Upload an image (PNG / JPG / BMP / WebP)", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if up is None:
        st.info("👆 Choose an image to start the live RGB classification.")
        return

    img = Image.open(up).convert("RGB")
    c1, c2 = st.columns([2, 1])
    resize = c2.selectbox("Resize to", ["original", "640×480", "1280×720", "1920×1080"], index=0)
    if resize != "original":
        ww, hh = resize.replace("×", "x").split("x")
        img = img.resize((int(ww), int(hh)))
    rgb = np.asarray(img)
    a = analyse(rgb)

    c1.markdown(f"**{img.width} × {img.height} = {img.width * img.height:,} pixels → "
                f"{a['warps']:,} warps of 32**")

    # ──────────────── headline metrics ────────────────
    m = st.columns(5)
    m[0].metric("Red pixels", f"{a['counts'][0]:,} ({a['counts'][0]/a['counts'].sum():.0%})")
    m[1].metric("Green pixels", f"{a['counts'][1]:,} ({a['counts'][1]/a['counts'].sum():.0%})")
    m[2].metric("Blue pixels", f"{a['counts'][2]:,} ({a['counts'][2]/a['counts'].sum():.0%})")
    m[3].metric("Paths / warp (P)", f"{a['P']:.2f}")
    m[4].metric("Mixed warps", f"{a['mixed']:.1%}")

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP-BY-STEP VISUAL PIPELINE  (matches the presentation slide layout)
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("🔬 Step-by-step: Input → Classify → Sort → Process")

    cols = st.columns(4)

    # 1. Original
    cols[0].image(rgb, caption="① Original Image", use_container_width=True)

    # 2. Classified (category map in solid R/G/B)
    cat_vis = PALETTE[a["cat"]]
    cols[1].image(cat_vis, caption="② Classified by dominant channel", use_container_width=True)

    # 3. Sorted (pixels grouped by category — shows what the radix sort produces)
    sorted_vis = PALETTE[a["sorted_cat"]]
    cols[2].image(sorted_vis, caption="③ Sorted by category (batch order)", use_container_width=True)

    # 4. Filtered output
    out_img = transform(rgb, a["cat"])
    cols[3].image(out_img, caption="④ Filter output (boost dominant +20, dampen others ×0.9)",
                  use_container_width=True)

    # ──────────────── formula walkthrough ────────────────
    st.divider()
    st.subheader("📐 How the formula classifies each pixel")

    ex_col1, ex_col2 = st.columns([1, 1])

    with ex_col1:
        st.markdown("""
**Classification per pixel:**

For a pixel with values **(R, G, B)**:

| Condition | Category | Action |
|-----------|----------|--------|
| R ≥ G **and** R ≥ B | **Red** (0) | R ← min(R+20, 255), G ← G×9÷10, B ← B×9÷10 |
| G ≥ R **and** G ≥ B | **Green** (1) | G ← min(G+20, 255), R ← R×9÷10, B ← B×9÷10 |
| Otherwise | **Blue** (2) | B ← min(B+20, 255), R ← R×9÷10, G ← G×9÷10 |

The **boost** (`+20`, saturated at 255) emphasises the dominant colour channel.
The **dampen** (`×0.9`) suppresses the other two.
""")

    with ex_col2:
        st.markdown("**Live sample pixels from your image:**")
        sample_start = st.number_input("Start pixel index", 0, max(0, rgb.shape[0]*rgb.shape[1] - 10), 0)
        st.markdown(pixel_detail_html(rgb, a["cat"], int(sample_start), count=10), unsafe_allow_html=True)

    # ──────────────── before / after example ────────────────
    st.divider()
    st.subheader("🔍 Before → After: pixel-level example")

    # pick a sample pixel
    h, w = rgb.shape[:2]
    sample_y = st.slider("Pick row", 0, h - 1, h // 2)
    sample_x = st.slider("Pick column", 0, w - 1, w // 2)

    px = rgb[sample_y, sample_x]
    r, g, b = int(px[0]), int(px[1]), int(px[2])
    c = int(a["cat"][sample_y, sample_x])
    cat_name = NAMES[c]
    out_px = out_img[sample_y, sample_x]
    or2, og, ob = int(out_px[0]), int(out_px[1]), int(out_px[2])

    bc1, bc2, bc3 = st.columns(3)
    bc1.markdown(f"""
**Input pixel ({sample_y}, {sample_x})**
- R = **{r}**, G = **{g}**, B = **{b}**
""")
    bc2.markdown(f"""
**Classification step**
- R≥G? **{'Yes' if r >= g else 'No'}**, R≥B? **{'Yes' if r >= b else 'No'}**
{f"- ✅ **Red-dominant** (R highest)" if c == 0 else ""}
{f"- G≥R? **{'Yes' if g >= r else 'No'}**, G≥B? **{'Yes' if g >= b else 'No'}**" if c != 0 else ""}
{f"- ✅ **Green-dominant** (G highest)" if c == 1 else ""}
{f"- ✅ **Blue-dominant** (B highest)" if c == 2 else ""}
- **Category = {c} ({cat_name.upper()})**
""")
    bc3.markdown(f"""
**Output pixel (after filter)**
- R: {r} → **{or2}** {'(+20 boost)' if c == 0 else '(×0.9)'}
- G: {g} → **{og}** {'(+20 boost)' if c == 1 else '(×0.9)'}
- B: {b} → **{ob}** {'(+20 boost)' if c == 2 else '(×0.9)'}
""")

    # ──────────────── divergence statistics ────────────────
    st.divider()
    st.subheader("⚡ Warp divergence statistics")

    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.metric("Entropy (normalised)", f"{a['entropy']:.3f}")
        st.metric("Paths/warp BEFORE sort", f"{a['P']:.3f}")
        st.metric("Paths/warp AFTER sort", f"{a['P_sorted']:.3f}")
        reduction = (1.0 - a["P_sorted"] / a["P"]) * 100 if a["P"] > 0 else 0
        st.metric("Path reduction from sorting", f"{reduction:.1f}%")

    with dcol2:
        st.markdown("**Why this matters for the GPU:**")
        st.markdown(f"""
- In a 32-thread warp, if threads take **{a['P']:.1f} different branches** on average, the
  GPU must serialise those paths → the kernel runs **~{a['P']:.1f}× slower** than a
  uniform (no divergence) workload.
- After **sort-then-batch**, warps have only **{a['P_sorted']:.2f}** paths on average, so
  divergence is almost eliminated — but sorting has its own cost.
- The **adaptive rule** decides which approach wins: `(P−1) × W > T`
""")

    # ──────────────── adaptive decision table ────────────────
    st.divider()
    st.subheader("🎯 Adaptive decision for this image")
    st.dataframe(decision_table(a, T), hide_index=True, use_container_width=True)
    st.caption("Branch work counts each path a warp executes as one W-iteration loop. Sorting also adds a "
               "fixed classify + sort cost, which is why direct still wins when (P − 1) × W is small.")

    # ──────────────── 5×5 patch numerical walkthrough ────────────────
    st.divider()
    st.subheader("📊 Worked numerical: 5 × 5 pixel patch")
    p1, p2 = st.columns(2)
    y_patch = p1.number_input("Patch top row", 0, max(0, rgb.shape[0] - 5), min(138, max(0, rgb.shape[0] - 5)))
    x_patch = p2.number_input("Patch left column", 0, max(0, rgb.shape[1] - 5), min(171, max(0, rgb.shape[1] - 5)))
    pt = patch_table(rgb, a["cat"], int(y_patch), int(x_patch))
    st.dataframe(pt, hide_index=True, use_container_width=True)
    patch_cat = a["cat"][int(y_patch):int(y_patch) + 5, int(x_patch):int(x_patch) + 5].ravel()
    total = int(pt["paths"].sum())
    srt = np.sort(patch_cat)
    sorted_total = sum(len(set(srt[k:k + 5].tolist())) for k in range(0, len(srt), 5))
    rows = len(pt)
    st.markdown(f"Direct: {' + '.join(map(str, pt['paths']))} = **{total} paths**, P = {total}/{rows} = "
                f"**{total / rows:.1f}**. After sorting ({''.join('RGB'[c] for c in srt)}): **{sorted_total} paths**. "
                f"At W = 64: {total} × 64 = {total * 64} vs {sorted_total} × 64 = {sorted_total * 64} iterations "
                f"→ **{total / sorted_total:.2f}×** less branch work. Rule: ({total / rows:.1f} − 1) × 64 = "
                f"{(total / rows - 1) * 64:.1f} {'>' if (total / rows - 1) * 64 > T else '≤'} {T:g} → "
                f"**{'batch' if (total / rows - 1) * 64 > T else 'direct'}**.")
