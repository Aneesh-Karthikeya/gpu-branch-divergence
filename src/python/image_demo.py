"""Make an explained output picture for one input image, using the project's RGB rules.

    python src\\python\\image_demo.py images\\input.png            -> results\\image\\<name>_explained.png
    python src\\python\\image_demo.py images\\input.png 1920x1080  (optional resize)

The picture shows: input -> R, G, B channels -> category map (dominant channel = GPU branch)
-> sorted categories -> filtered output, plus a 5x5 pixel patch with its numbers and the
adaptive decision. The rules match src/cuda/main.cu (category(), transform_pixel() with work 0).
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WARP, T = 32, 58.0
PALETTE = np.array([[220, 60, 60], [60, 170, 80], [60, 110, 220]], dtype=np.uint8)


def categories(rgb):
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return np.where((r >= g) & (r >= b), 0, np.where((g >= r) & (g >= b), 1, 2)).astype(np.uint8)


def transform(rgb, cat):
    x = rgb.astype(np.int32)
    out = x * 9 // 10                                   # other two channels x 0.9
    for c in range(3):
        m = cat == c
        out[..., c][m] = np.minimum(x[..., c][m] + 20, 255)  # dominant channel +20, max 255
    return out.astype(np.uint8)


def paths_per_warp(flat):
    n = len(flat) // WARP * WARP
    w = flat[:n].reshape(-1, WARP)
    return sum((w == c).any(axis=1).astype(np.int32) for c in range(3))


def most_mixed_patch(cat, size=5):
    best = (-1, 0, 0)
    for y in range(0, cat.shape[0] - size + 1, 2):
        for x in range(0, cat.shape[1] - size + 1, 2):
            s = sum(len(set(row.tolist())) for row in cat[y:y + size, x:x + size])
            if s > best[0]:
                best = (s, y, x)
    return best[1], best[2]


def main():
    if len(sys.argv) < 2:  # no arguments (e.g. VS Code Run button): every picture in images\
        pics = sorted(p for p in (ROOT / "images").glob("*")
                      if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        if not pics:
            sys.exit("Put a picture in the images folder first.\n" + __doc__)
        for p in pics:
            explain(p, None)
        return
    explain(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)


def explain(src, size):
    img = Image.open(src).convert("RGB")
    if size:
        img = img.resize(tuple(int(v) for v in size.lower().split("x")))
    rgb = np.asarray(img)
    H, W, _ = rgb.shape
    cat = categories(rgb)
    flat = cat.ravel()
    counts = np.bincount(flat, minlength=3)
    p = counts / counts.sum()
    entropy = -sum(v * math.log2(v) for v in p if v > 0) / math.log2(3)
    paths = paths_per_warp(flat)
    P, mixed = paths.mean(), (paths > 1).mean()
    sorted_cat = np.sort(flat, kind="stable")
    P_sorted = paths_per_warp(sorted_cat).mean()
    out = transform(rgb, cat)

    # ---- 5x5 patch numerical
    py, px = most_mixed_patch(cat)
    patch, pcat = rgb[py:py + 5, px:px + 5], cat[py:py + 5, px:px + 5]
    row_paths = [len(set(r.tolist())) for r in pcat]
    srt = np.sort(pcat.ravel())
    sorted_paths = [len(set(srt[k:k + 5].tolist())) for k in range(0, 25, 5)]
    pr, pg, pb = (int(v) for v in patch[0, 0])
    qr, qg, qb = (int(v) for v in out[py, px])
    ch = "RGB"[pcat[0, 0]]

    # ---- figure
    fig = plt.figure(figsize=(18, 11), dpi=110)
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05], hspace=0.35, wspace=0.12)
    def show(pos, im, title, sub):
        ax = fig.add_subplot(gs[pos])
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel(sub, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        return ax

    show((0, 0), rgb, "1. Input image", f"{W} x {H} = {W * H:,} pixels")
    for i, (name, cmap) in enumerate([("Red", "Reds"), ("Green", "Greens"), ("Blue", "Blues")]):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(rgb[..., i], cmap=cmap, vmin=0, vmax=255)
        ax.set_title(f"2{'abc'[i]}. {name} channel (0-255)", fontsize=13, fontweight="bold")
        ax.set_xlabel(f"darker = more {name.lower()} · mean {rgb[..., i].mean():.0f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    a = show((1, 0), PALETTE[cat], "3. Category map = GPU branch",
             f"R {p[0]:.0%} · G {p[1]:.0%} · B {p[2]:.0%}  (largest channel wins)")
    a.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 5, 5, fill=False, ec="yellow", lw=2))
    show((1, 1), PALETTE[sorted_cat.reshape(H, W)], "4. After sort-then-batch",
         f"paths per warp {P:.2f} -> {P_sorted:.3f}")
    show((1, 2), out, "5. Output image (filter)", "dominant +20, others x0.9")
    ax = fig.add_subplot(gs[1, 3])
    ax.imshow(PALETTE[pcat], interpolation="nearest")
    for i in range(5):
        for j in range(5):
            r, g, b = (int(v) for v in patch[i, j])
            ax.text(j, i, f"{'RGB'[pcat[i, j]]}\n{r}\n{g}\n{b}", ha="center", va="center", fontsize=7,
                    color="white", linespacing=1.0)
        ax.text(5.0, i, f"{row_paths[i]} paths", va="center", fontsize=9)
    ax.set_xlim(-0.5, 6.2)
    ax.set_title(f"6. 5x5 patch at ({py},{px}) (yellow box)", fontsize=13, fontweight="bold")
    ax.set_xlabel("each row = one 5-thread warp", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    s64 = (P - 1) * 64
    s16 = (P - 1) * 16
    tp = sum(row_paths)
    ts = sum(sorted_paths)
    text = (
        "HOW TO READ THIS\n"
        "Every pixel has 3 numbers: Red, Green, Blue (0-255). The GPU checks which one is biggest and takes that branch:  "
        "R biggest -> red branch,  G biggest -> green branch,  B biggest -> blue branch  (ties: R, then G, then B).\n"
        "32 neighbouring pixels form a WARP. If a warp holds several colours, the GPU must run each branch one after another (divergence).\n\n"
        f"WHOLE IMAGE:  {len(paths):,} warps · {mixed:.1%} of warps are mixed · paths per warp P = {P:.2f} · entropy = {entropy:.2f}.  "
        f"Sorting pixels by colour first gives P = {P_sorted:.3f} (almost every warp has one colour).\n"
        f"ADAPTIVE RULE  (P - 1) x W > T = {T:g}:   W = 16 -> {s16:.1f} -> {'BATCH' if s16 > T else 'DIRECT'}      "
        f"W = 64 -> {s64:.1f} -> {'BATCH' if s64 > T else 'DIRECT'}\n\n"
        f"PIXEL EXAMPLE (top-left of patch):  ({pr},{pg},{pb}) -> biggest is {ch} -> {ch} +20, others x0.9 -> ({qr},{qg},{qb})\n"
        f"PATCH NUMERICAL:  direct = {' + '.join(map(str, row_paths))} = {tp} paths (P = {tp / 5:.1f});  after sorting "
        f"{''.join('RGB'[c] for c in srt)} = {' + '.join(map(str, sorted_paths))} = {ts} paths.   "
        f"At W = 64: {tp} x 64 = {tp * 64} vs {ts} x 64 = {ts * 64} loop iterations -> {tp / ts:.2f}x less branch work."
    )
    tax = fig.add_subplot(gs[2, :])
    tax.axis("off")
    tax.text(0.0, 1.0, text, va="top", ha="left", fontsize=11.5, family="monospace", wrap=True,
             bbox=dict(boxstyle="round,pad=0.8", fc="#f6f6f2", ec="#bbbbbb"))
    fig.suptitle("RGB branch divergence on your image: direct vs sort-then-batch", fontsize=17, fontweight="bold")

    dst_dir = ROOT / "results" / "image"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{src.stem}_explained.png"
    fig.savefig(dst, bbox_inches="tight")
    Image.fromarray(out).save(dst_dir / f"{src.stem}_output.png")
    print(text)
    print(f"\nSaved {dst}\nSaved {dst_dir / (src.stem + '_output.png')}")


if __name__ == "__main__":
    main()
