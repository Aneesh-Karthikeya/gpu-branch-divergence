"""Interactive dashboard for the GPU branch-divergence study.   streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))
from analyze import CALIBRATION, OUT, evaluate, load  # noqa: E402  (shared loading / metrics)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_tab  # noqa: E402  (upload-your-own-image tab)

st.set_page_config(page_title="GPU Divergence Study", layout="wide")
st.title("GPU Branch Divergence: Direct vs Sort-then-Batch")
st.caption("Direct CUDA (one thread per pixel, divergent branches) vs classify → 2-bit radix sort → "
           "grouped processing, plus an adaptive selector. All times are medians of CUDA-event timings.")

data = load()
if data.empty:
    st.info("No benchmark data yet. Run the whole pipeline from the project root:")
    st.code(".\\run_all.ps1            # build, benchmark, calibrate, check, analyse, open this dashboard\n"
            ".\\coa_divergence.exe 1920 1080 30 all random 64   # or a single case")
    st.stop()

threshold = json.loads(CALIBRATION.read_text())["threshold"] if CALIBRATION.exists() else None
first = data.iloc[0]
st.markdown(f"**GPU:** {first['gpu']} (CC {first['compute_capability']}) · **CUDA** {first['cuda_driver']} · "
            f"**cases:** {len(data)} · **repetitions/case:** {int(first['repetitions'])}")

# ---------------------------------------------------------------- headline metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cases where batch wins", f"{(data['oracle'] == 'batch').sum()} / {len(data)}")
c2.metric("Best batch speedup", f"{data['speedup'].max():.2f}×")
c3.metric("Worst batch slowdown", f"{1 / data['speedup'].min():.1f}×")
if threshold is not None:
    ev = evaluate(data[data["split"] == "test"], threshold)
    if ev:
        c4.metric("Adaptive accuracy (held-out)", f"{ev['accuracy']:.0%}", f"mean regret {ev['mean_regret']:.3f}×",
                  delta_color="off")

tab_work, tab_size, tab_adapt, tab_image, tab_data = st.tabs(
    ["Effect of branch work", "Effect of image size", "Adaptive policy", "Your image", "Raw data"])

# ---------------------------------------------------------------- uploaded image
with tab_image:
    image_tab.render(st, threshold)

# ---------------------------------------------------------------- branch work
with tab_work:
    sizes = sorted(data["size"].unique(), key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1]))
    default = sizes.index("1920x1080") if "1920x1080" in sizes else 0
    size = st.selectbox("Image size", sizes, index=default)
    sel = data[data["size"] == size]
    left, right = st.columns(2)
    with left:
        st.subheader("Speedup (direct / batch)")
        st.line_chart(sel.pivot_table(index="work", columns="distribution", values="speedup"))
        st.caption("Above 1 = sort-then-batch is faster. Divergent inputs (random, skewed) cross over as branch "
                   "work grows; clustered input never diverges, so grouping only adds overhead.")
    with right:
        st.subheader("Direct-kernel divergence penalty")
        piv = sel.pivot_table(index="work", columns="distribution", values="direct_ms")
        if "clustered" in piv:
            st.line_chart(piv.div(piv["clustered"], axis=0).drop(columns="clustered"))
            st.caption("Direct time relative to the divergence-free clustered input. It approaches the "
                       "sampled paths-per-warp (random 3.0, skewed ≈2.6): divergent paths run one after another.")
    dist = st.radio("Batch phase breakdown for", sorted(sel["distribution"].unique()), horizontal=True)
    phases = sel[sel["distribution"] == dist].set_index("work")[["classify_ms", "sort_ms", "process_ms"]]
    st.bar_chart(phases)

# ---------------------------------------------------------------- image size
with tab_size:
    works = sorted(data["work"].unique())
    work = st.select_slider("Branch work", works, value=works[-1])
    sel = data[data["work"] == work].sort_values("pixels")
    t = sel.pivot_table(index="pixels", columns="distribution", values=["direct_ms", "batch_ms"])
    t.columns = [f"{m.replace('_ms', '')} ({d})" for m, d in t.columns]
    st.line_chart(t)
    st.dataframe(sel[["distribution", "size", "direct_ms", "batch_ms", "speedup", "mpix_per_s_direct",
                      "mpix_per_s_batch", "oracle"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- adaptive
with tab_adapt:
    st.markdown("Rule: **choose sort-then-batch iff (paths per warp − 1) × work > T**. "
                "T is fitted on the 1920×1080 training sweep only and evaluated on the other sizes.")
    t_user = st.slider("Threshold T (fitted value pre-selected)", 0.0, 520.0,
                       float(threshold) if threshold is not None else 58.0, 1.0)
    rows = []
    for split in ("train", "test"):
        ev = evaluate(data[data["split"] == split], t_user)
        if ev:
            rows.append({"split": split, "cases": ev["rows"], "accuracy": f"{ev['accuracy']:.1%}",
                         "mean regret": round(ev["mean_regret"], 4), "worst regret": round(ev["worst_regret"], 4),
                         "always direct": round(ev["always_direct_mean_regret"], 3),
                         "always batch": round(ev["always_batch_mean_regret"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Regret = time of the chosen method / time of the faster method (1.0 = perfect).")
    st.scatter_chart(data.assign(score=data["score"], speedup=data["speedup"]),
                     x="score", y="speedup", color="distribution")
    wrong = data[(data["score"] > t_user).map({True: "batch", False: "direct"}) != data["oracle"]]
    if not wrong.empty:
        st.markdown("**Mispredicted cases at this T**")
        st.dataframe(wrong[["split", "distribution", "size", "work", "score", "direct_ms", "batch_ms"]],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- raw
with tab_data:
    st.dataframe(data, hide_index=True, width="stretch")
    pngs = sorted(OUT.glob("*.png"))
    if pngs:
        st.subheader("Publication graphs (results/graphs)")
        cols = st.columns(2)
        for i, png in enumerate(pngs):
            cols[i % 2].image(str(png), caption=png.name)
