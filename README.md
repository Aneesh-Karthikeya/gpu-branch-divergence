# Sort-Then-Batch for GPU Branch-Divergence Mitigation

**Research title:** An Adaptive Sort-Then-Batch Framework for Divergence Mitigation in Content-Adaptive Color Image Processing on NVIDIA GPUs
(Computer Organization & Architecture course project)

When the 32 threads of a GPU warp take different branches, the paths run one after another (SIMT divergence). This project measures whether **grouping pixels by branch category** (classify → sort → process) removes that cost, when the reordering overhead makes grouping a net loss, and whether a cheap runtime test can choose the right method.

| Method | What it does |
|---|---|
| CPU reference | Single-threaded loop. Its output is the correctness oracle. |
| GPU direct | One thread per pixel with data-dependent branches (divergent baseline). |
| GPU sort-then-batch | Classify into a 1-byte key → CUB radix sort on only 2 bits → process in category order and scatter back. |
| Adaptive | Samples 256 warps and chooses batch iff `(paths_per_warp − 1) × work > T`. T is fitted on training data. |

## Key results (RTX 4060 Laptop GPU, 78 cases, all bit-exact)
- **Light filter (work 0):** divergence is almost free and sort-then-batch is **3.4–8.1× slower**.
- **Heavy branches (work 256):** the direct kernel slows down by about the number of paths per warp (2.92× for random input with 3.00 paths/warp). Sort-then-batch wins by up to **2.5×**, and its process kernel costs the same as a divergence-free run.
- **Entropy misleads:** skewed input has entropy 0.36, yet 97% of warps diverge. Measuring mixing per warp is what works.
- **Adaptive rule:** T = 58, fitted on 1080p only. It picks the faster method in **47/48 held-out cases**, with mean regret 1.005×.

Details are in [paper/research_paper_draft.md](paper/research_paper_draft.md) and [results/summary.md](results/summary.md).

![Speedup vs branch work](results/graphs/speedup_vs_work.png)

**What one picture looks like to the GPU** (each colour in the category map is a different branch):

![Explained example](results/image/waves_explained.png)

## Requirements
- Windows 10/11 with an NVIDIA GPU and a current driver
- CUDA Toolkit (tested with 13.5; CUB is bundled with it)
- Visual Studio 2022 or Build Tools with **Desktop development with C++** (x64)
- Python 3.10+ with the packages in `requirements.txt`

## One-click run
```powershell
.\run_all.ps1                 # build → train sweep → calibrate T → test matrix → checks → graphs → dashboard
.\run_all.ps1 -NoDashboard    # stop after writing graphs and results/summary.md
.\run_all.ps1 -SkipBuild      # reuse the existing coa_divergence.exe
.\run_all.ps1 -Arch sm_86 -Reps 50   # another GPU architecture / more repetitions
```
The script finds Visual Studio itself, deletes old CSVs so stale data never mixes in, and takes about 5 minutes.

## Manual build and run
From a 64-bit Developer PowerShell for VS 2022:
```powershell
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/Zc:preprocessor" src\cuda\main.cu -o coa_divergence.exe
```
`/Zc:preprocessor` is required with CUDA 13 + MSVC. Change `sm_89` to match your GPU (RTX 30xx: `sm_86`, RTX 40xx: `sm_89`).

```powershell
# coa_divergence.exe [width height reps [mode [distribution [work [threshold]]]]]
.\coa_divergence.exe                                  # 1920x1080, 10 reps, all methods, random, work 0
.\coa_divergence.exe 1920 1080 30 all random 64       # heavy branches: batch should win
.\coa_divergence.exe 3840 2160 30 all clustered 64    # no divergence: direct should win
.\coa_divergence.exe 1920 1080 30 adaptive skewed 128 # run only the method the adaptive policy picks
```
| Argument | Values | Default |
|---|---|---|
| mode | `all` \| `direct` \| `batch` \| `adaptive` | `all` |
| distribution | `random` (uniform RGB) \| `clustered` (64×64 single-category regions) \| `skewed` (90/5/5 %) | `random` |
| work | refinement iterations per branch; 0 = original light filter | `0` |
| threshold | adaptive T | `58` |

Each run prints the median time, standard deviation and phase breakdown, along with mismatch counts and the divergence predictors (entropy, % mixed warps, paths per warp). It writes `results/raw/benchmark_<dist>_<W>x<H>_w<work>.csv`. The exit code is 2 if any method produced a wrong pixel.

## Analysis, checks, dashboard
```powershell
python tests\check_results.py          # correctness, timing consistency, adaptive rule consistency
python src\python\analyze.py           # fit T, evaluate on held-out sizes, write graphs + results/summary.md
python src\python\analyze.py --calibrate   # only print the fitted T
streamlit run dashboard\app.py         # interactive: work sweep, size scaling, adjustable T, raw data
```

## Your own image (RGB input → explained output picture)
Put a picture in `images\` and run:
```powershell
python src\python\image_demo.py images\waves.png               # or add 1920x1080 to resize first
```
It writes `results\image\<name>_explained.png` (input, R/G/B channels, category map = GPU branch per pixel,
sorted categories, filtered output, a 5×5 patch with its numbers and the adaptive decision) and
`results\image\<name>_output.png` (filtered picture only). `run_all.ps1` does this for every picture in `images\`.
The dashboard's **Your image** tab does the same for an uploaded picture. These use the same rules as
`main.cu` (`category()`, `transform_pixel()` with work 0, warps of 32), computed in Python, so they show
divergence and the adaptive choice but no GPU timings.

## Measurement methodology
- **Medians of 30 repetitions** timed with CUDA events. The standard deviation is recorded too.
- **300 ms warm-up, then per-repetition interleaving** of direct and batch. Laptop GPUs change clocks under load. Without this, back-to-back timing biased one case by about 30%.
- **Batch time = classify + sort + process.** All buffers and CUB scratch memory are allocated outside the timed region.
- **Transfers are timed separately** (H2D/D2H) and excluded from kernel times. The CPU time is a single-threaded single run and is reported only for context.
- **Correctness:** after timing, the output buffer is cleared, each method runs once more, and every pixel is compared with the CPU result.
- **Train/test protocol for T:** fitted on 1920×1080 only and evaluated on the four other sizes.
- **Deterministic inputs:** seed 20261110. The GPU, CUDA versions and timestamp are recorded in every CSV.

## Project layout
| Path | Content |
|---|---|
| `src/cuda/main.cu` | CPU reference, kernels, CUB pipeline, adaptive policy, CSV output |
| `src/python/analyze.py` | calibration, evaluation, graphs, `results/summary.md` |
| `tests/check_results.py` | result validation (exit code 0 = pass) |
| `src/python/image_demo.py`, `images/`, `results/image/` | your own image → explained output picture |
| `dashboard/image_tab.py` | dashboard "Your image" upload tab |
| `dashboard/app.py` | Streamlit dashboard |
| `run_all.ps1` | full reproducible pipeline |
| `paper/` | paper draft, methodology checklist, references |
| `results/raw/`, `results/graphs/` | generated CSVs and figures |

## Known limitations
The workload is a synthetic filter with three categories and tunable branch work. The inputs are synthetic (natural photos are future work). Results come from one laptop GPU, and T must be recalibrated on other hardware (`run_all.ps1` does this). Branch efficiency is inferred from timings: Nsight Compute counters would give direct evidence. The adaptive policy samples on the host. See section 8 of the paper.
