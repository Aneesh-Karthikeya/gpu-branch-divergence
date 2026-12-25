# An Adaptive Sort-Then-Batch Framework for Divergence Mitigation in Content-Adaptive Color Image Processing on NVIDIA GPUs

**Institution:** Department of Computer Science and Engineering, SRM University AP  
**Course:** Computer Organization and Architecture  
**Date:** 18 November 2026

## Abstract
GPUs execute threads in 32-wide warps under a single-instruction, multiple-thread (SIMT) model. When threads of one warp take different data-dependent branches, the paths execute one after another with the other lanes masked off. We study whether reordering work, by classifying pixels, sorting them by category and processing each category contiguously, can recover this loss in a content-adaptive colour filter, and when the reordering overhead makes it a net loss. We implement a CPU reference, a direct one-thread-per-pixel CUDA kernel, a sort-then-batch pipeline (classify → 2-bit CUB radix sort → grouped processing), and an adaptive selector. We evaluate them on an NVIDIA GeForce RTX 4060 Laptop GPU over 78 cases: three input distributions, five image sizes from 640×480 to 3840×2160, and a branch-work parameter from 0 to 256 iterations. All 78 cases produce bit-exact output against the CPU reference. For the original lightweight filter (work 0), divergence is almost free and sort-then-batch is **3.4–8.1× slower** than direct execution. As branch bodies grow, the direct kernel's cost grows with the number of distinct paths per warp: its slowdown relative to a divergence-free input reaches 2.92× for random input (3.00 paths/warp measured) and 2.57× for skewed input (2.63 paths/warp). Sort-then-batch then wins by up to **2.51×** at 1920×1080 and 2.34× at 4K. Global category entropy is a misleading predictor (skewed input: entropy 0.36, yet 97% of warps diverge). A one-parameter rule on *sampled paths-per-warp × branch work*, fitted only on a 1080p training sweep, picks the faster method in **47 of 48 held-out cases (97.9%)**, with a mean time only 0.5% above an oracle.

**Keywords:** CUDA, GPU architecture, SIMT, warp divergence, data remapping, radix sort, image processing, adaptive execution.

## 1. Introduction
Modern GPUs get their throughput from running many lightweight threads. CUDA groups threads into warps of 32 that share one instruction stream. If lanes of a warp follow different control-flow paths, the hardware executes each path in turn with only the matching lanes active. A branch-heavy kernel can therefore lose up to a factor equal to the number of distinct paths per warp.

Content-adaptive image operations are a natural case study: each pixel chooses a processing path from its own value. Adjacent pixels often fall into different categories, so a direct one-thread-per-pixel kernel can diverge in nearly every warp.

A known remedy is *data remapping*: reorder the work so that threads with the same control flow sit in the same warp [3–5]. Reordering is not free. It needs a classification pass, a sort or partition, and an indirect gather/scatter of the data. This project asks:

> **When does sorting pixels by processing category reduce the cost of branch divergence enough to pay for classification, sorting and reordering, and can a cheap runtime test predict it?**

### Contributions
1. A controlled workload whose per-branch cost is tunable (`work`), with three structurally different branch bodies that the compiler cannot merge, so the cost of divergence can be swept rather than assumed.
2. A sort-then-batch pipeline that sorts 1-byte keys on only the 2 significant bits with CUB radix sort, with phase-level timing of classify, sort and process.
3. Measurements showing that the direct kernel's divergence penalty tracks the sampled number of paths per warp, and that warp-level mixing predicts divergence where global entropy does not.
4. An adaptive selector with one interpretable parameter, fitted on a training split and evaluated on held-out image sizes.
5. A methodology note: on a laptop GPU, timing two methods back to back can bias the comparison by about 30% through clock boosting (DVFS). Warm-up and per-repetition interleaving remove this bias.

## 2. Background
### 2.1 SIMT and warp divergence
NVIDIA's CUDA Programming Guide [1, 2] describes warps of 32 threads that execute a common instruction stream. When a data-dependent branch splits a warp, the paths execute with inactive lanes masked. Divergence is a *within-warp* effect: two warps on different paths cost nothing extra. For short branch bodies the compiler may also use predication (if-conversion), which makes divergence nearly free. That is why the cost has to be measured, not assumed.

### 2.2 Data remapping
Branch and data herding [3], on-GPU thread-data remapping [4] and dynamic data remapping [5] all reorganise work so that warps become control-flow-uniform. All of them trade extra memory traffic and preprocessing for better SIMT efficiency, so the whole pipeline, not just the final kernel, must be timed.

## 3. Problem Definition
Each pixel is an RGBA tuple of 8-bit channels and is assigned one of three categories by its dominant channel (ties go to red, then green). The filter boosts the dominant channel by 20 (saturating at 255), scales the other two by 0.9 using integer arithmetic, and preserves alpha.

**Tunable branch work.** With `work = W > 0`, each category additionally runs W iterations of its own integer recurrence: xorshift32 for red, LCG with multiply–xorshift folds for green, rotate–add–multiply for blue. Each body is about six dependent 32-bit ALU operations. The recurrence yields a deterministic 0/1 dither added to the boosted channel. Because the three loops differ in structure, the compiler cannot merge them, and a warp holding k categories must execute k loops. With W = 0 the filter is exactly the original one. Everything is integer arithmetic, so CPU and GPU outputs must match bit for bit.

This is a controlled architecture experiment, not a claim of a state-of-the-art image filter. W stands in for real per-category work such as different convolution kernels or tone curves per region.

## 4. Methods
### 4.1 CPU reference
A single-threaded loop classifies and transforms every pixel. Its output is the correctness oracle.

### 4.2 Direct CUDA
One thread per pixel (256-thread blocks) computes the category and calls the shared `transform_pixel` function. Branch divergence occurs wherever a warp's 32 consecutive pixels span several categories.

### 4.3 Sort-then-batch
1. **Classify:** write a 1-byte category key and the original index for every pixel.
2. **Sort:** `cub::DeviceRadixSort::SortPairs` on (key, index) restricted to bits [0, 2). Because only 3 categories exist, one radix pass is enough. A generic 32-bit sort such as `thrust::sort_by_key` on `int` keys does far more work than necessary.
3. **Process:** thread *i* reads `index[i]`, gathers that pixel, applies the transform for `key[i]`, and scatters the result back to the original position. Every warp except the two at category boundaries is control-flow-uniform.

All buffers and the CUB scratch space are allocated once, outside the timed region. The reported batch time is classify + sort + process.

### 4.4 Adaptive policy
Direct cost grows roughly with *P × W*, where *P* is the mean number of distinct categories per warp. Batch pays about one path plus a per-pixel overhead for classification, sorting and scattering. The selector therefore estimates *P* on the host from 256 sampled warps and chooses:

> **batch iff (P − 1) × W > T**

T is the only parameter. It is fitted only on a training split, by minimising mean regret and taking the midpoint of the optimal interval, and it is then frozen.

## 5. Experimental Setup
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, compute capability 8.9), driver 621.24. *[Add laptop model, CPU, RAM and power mode.]*  
**Software:** Windows 11, CUDA 13.5 (`nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/Zc:preprocessor"`), MSVC 2022 Build Tools, CUB/CCCL, Python 3.12, pandas, Matplotlib, Streamlit.  
**Inputs:** deterministic synthetic images, seed 20261110:
- *random*: uniform RGB, so categories are about equally likely and independent per pixel;
- *clustered*: 64×64-pixel regions, each drawn from one category, so no warp mixes categories;
- *skewed*: 90% red-dominant pixels, 5% green, 5% blue, independent per pixel.

**Design:**
- *Training split:* 1920×1080 × 3 distributions × W ∈ {0, 1, 2, 4, …, 256} (30 cases).
- *Test split:* {640×480, 1280×720, 2560×1440, 3840×2160} × 3 distributions × W ∈ {0, 16, 64, 256} (48 cases).

**Timing procedure:** for each case:
1. Run the requested methods for 300 ms of wall time so the GPU reaches a steady clock state.
2. Run 30 measured repetitions. Within each repetition, direct and batch are timed one after the other, each with CUDA events.
3. Report the median and standard deviation.

Correctness is checked after timing by clearing the output buffer, running each method once more, and comparing every pixel with the CPU reference. Host↔device transfers are timed separately and excluded from kernel times. The whole pipeline is reproduced by `run_all.ps1`.

**Metrics:** median time (ms), speedup = direct / batch (> 1 means batch is faster), phase breakdown, throughput, mismatch count, *regret* = time of the chosen method / time of the faster method, and the three divergence predictors (normalised category entropy, fraction of mixed warps, mean paths per warp).

## 6. Results
All 78 cases report **zero mismatching pixels** for every method (`tests/check_results.py`). Full tables are in `results/summary.md`.

### 6.1 Divergence predictors
| Distribution | Normalised entropy | Mixed warps | Paths per warp |
|---|---|---|---|
| random | 1.000 | 100.0% | 3.00 |
| skewed | 0.360 | 96.6% | 2.62 |
| clustered | 0.995 | 0.0% | 1.00 |

Global entropy ranks the inputs wrongly. Clustered input has near-maximal entropy but no divergence at all. Skewed input has low entropy, yet almost every warp diverges: with 10% minority pixels, a 32-pixel warp contains at least one minority pixel with probability 1 − 0.9³² ≈ 97%. Divergence depends on what is mixed *inside each warp*, not on the global histogram.

### 6.2 Light workload (W = 0): divergence is nearly free and grouping loses
| 1920×1080, W = 0 | Direct (ms) | Batch total (ms) | Classify | Sort | Process | Speedup |
|---|---|---|---|---|---|---|
| random | 0.0415 | 0.2760 | 0.0312 | 0.0860 | 0.1572 | 0.15× |
| skewed | 0.0364 | 0.2294 | 0.0297 | 0.0870 | 0.1126 | 0.16× |
| clustered | 0.0333 | 0.1649 | 0.0287 | 0.0809 | 0.0553 | 0.20× |

With the original filter, direct time hardly depends on divergence (0.033–0.042 ms). The kernel is memory-bound and the branch bodies are only a few instructions. Across all sizes and distributions batch is 3.4–8.1× slower. Even the *process* phase alone is slower than the whole direct kernel, because the reordered accesses no longer coalesce: for random input, each category's pixels are spread across the whole image. The original version of this project used a full 32-bit `thrust::sort_by_key` and was 23–60× slower than direct. Restricting the radix sort to 2 bits of a 1-byte key cut the 1080p batch time from about 2.5 ms to 0.28 ms, but did not change the verdict at W = 0.

### 6.3 Heavy branches: the divergence penalty appears and grouping wins
![Speedup vs work](../results/graphs/speedup_vs_work.png)

| 1920×1080, W = 256 | Direct (ms) | Batch total (ms) | Process (ms) | Speedup |
|---|---|---|---|---|
| random | 2.143 | 0.856 | 0.735 | **2.51×** |
| skewed | 1.884 | 0.891 | 0.772 | **2.11×** |
| clustered | 0.734 | 0.846 | 0.734 | 0.87× |

![Divergence penalty](../results/graphs/divergence_penalty.png)

Relative to the divergence-free clustered run, the direct kernel is 2.92× slower on random input and 2.57× slower on skewed input. These ratios approach the measured 3.00 and 2.62 paths per warp, which is what the SIMT serialisation model predicts once branch bodies dominate run time. The batch *process* kernel on random input (0.735 ms) costs the same as the direct kernel on clustered input (0.734 ms). Grouping removes the divergence penalty completely, and what remains is the fixed overhead of classify + sort (about 0.12 ms at 1080p).

The crossover at 1080p lies between W = 16 and W = 32 for random input (1.04× at W = 32) and between W = 32 and W = 64 for skewed input (0.99× at W = 32, 1.40× at W = 64). On clustered input batch never wins: it reaches 0.87× of direct as W grows, because its overhead becomes relatively small but there is no divergence to remove.

![Batch breakdown](../results/graphs/batch_breakdown.png)

### 6.4 Image size
![Size scaling](../results/graphs/size_scaling.png)

At W = 256 both methods scale linearly with pixel count, and the speedup holds at every size: random 1.61× at 640×480, 2.34× at 3840×2160; skewed 1.60× and 1.98×. At small sizes, fixed costs such as kernel launches and the multi-kernel CUB sort make up a larger share, which pushes the crossover to slightly larger W.

### 6.5 Adaptive policy
![Adaptive decision](../results/graphs/adaptive_decision.png)

Fitting on the 1080p training split gives **T = 58.0**, which selects the faster method in all 30 training cases. On the 48 held-out cases:

| Policy | Accuracy | Mean regret | Worst regret |
|---|---|---|---|
| Always direct | 33 / 48 | 1.217× | – |
| Always batch | 15 / 48 | 2.768× | – |
| **Adaptive, (P − 1)·W > 58** | **47 / 48 (97.9%)** | **1.005×** | 1.235× |

The single miss is skewed 640×480 at W = 64 (score 103), where small-image fixed costs make batch 23% slower. The decision itself (sampling 256 warps on the host) takes a median of 0.034 ms. That is negligible next to heavy kernels but comparable to the light W = 0 kernels, where adaptivity gains nothing anyway.

### 6.6 Context: CPU and transfers
At 1920×1080 the single-threaded CPU reference takes 20.7 ms (W = 0) and about 1 s (W = 256). The host-to-device copy of the image (8 MB) takes about 1.06 ms, which is more than the W = 0 kernel itself. For light filters, end-to-end performance is dominated by PCIe transfer rather than by divergence.

## 7. Discussion
**When does reordering pay?** Only when two conditions hold together: (i) warps actually mix categories (P > 1), and (ii) the branch bodies are long enough for serialised execution to cost more than the classify, sort and gather/scatter overhead. Neither condition is enough alone. Random input with W = 0 has maximal divergence, but grouping is still 6.7× slower. Clustered input with W = 256 has heavy branches, but grouping is still slower. The product (P − 1)·W captures both conditions and is why a one-parameter rule generalises across image sizes.

**Why entropy fails.** Divergence is decided per warp. A spatially coherent image (clustered) can use all categories equally without any warp diverging. A dominated image (skewed) can diverge almost everywhere. A runtime selector should therefore sample warp-sized windows in scheduling order, not the global histogram.

**Cost of reordering.** At W = 0 the process phase alone (0.157 ms for random input) costs 2.8× the clustered process phase (0.055 ms), even though both run the same instructions. The extra cost is uncoalesced gathers and scatters through the index array. Sorting adds another ~0.08–0.12 ms at 1080p. A natural improvement is to reorder the pixel data once and keep it reordered across several filter passes, which amortises the sort.

**Measurement lesson.** In an early version, the methods were timed in sequence: direct first, then batch. On clustered 4K input, batch's process phase, whose arithmetic is identical to the direct kernel, came out 30% *faster* than direct, but only when it ran after direct in the same process. Run alone, it matched direct. The laptop GPU's clocks were changing under sustained load. A 300 ms warm-up plus per-repetition interleaving removed the artefact: afterwards the two agree within 0.3% (2.90 vs 2.89 ms). Comparisons on mobile GPUs need this kind of care.

## 8. Threats to Validity and Limitations
- The filter and its per-branch work are synthetic. The three branch bodies are balanced by instruction count, not by measured cycles.
- Only synthetic distributions were tested. Natural photographs are likely to sit between *clustered* and *skewed* in warp mixing.
- One GPU model. The fitted T depends on the hardware and must be recalibrated elsewhere; `run_all.ps1` does this automatically.
- Small images are noisy. At 640×480 a kernel runs for only about 0.01–0.1 ms, so launch jitter dominates: in some cases the standard deviation exceeds the median (skewed, W = 0: median 0.011 ms, sd 0.030 ms). Medians are robust to this, but the 640×480 results, including the adaptive policy's single miss, carry the most uncertainty.
- Laptop clocks and thermals vary from run to run (about 10% on 4K cases). Within-run comparisons are protected by interleaving, but absolute times across runs are not.
- Branch efficiency is inferred from timings, not from hardware counters. Nsight Compute metrics (`smsp__sass_average_branch_targets_threads_uniform`, warp execution efficiency) would provide direct evidence.
- The adaptive policy samples on the host. In a pipeline where the image already lives on the GPU, sampling would have to run on the device.
- Training and test splits differ in image size but share distributions and W levels. Held-out distributions would be a stricter test.

## 9. Conclusion
Sorting work by control-flow category does eliminate SIMT divergence. In our measurements, the grouped kernel ran exactly as fast as on a divergence-free input. Whether that helps overall depends on how much divergence costs compared with the cost of reordering. For a lightweight per-pixel filter it never pays: the direct kernel is memory-bound, and sort-then-batch is 3.4–8.1× slower. Once each branch carries a few dozen iterations of real work and warps genuinely mix categories, sort-then-batch wins by up to 2.5×. The hypothesis is therefore supported *conditionally*. A cheap warp-level sample combined with knowledge of the branch cost, (P − 1)·W > T, predicts the faster method in 97.9% of held-out cases. Global category entropy is not a reliable predictor of divergence.

**Future work:** natural-image datasets; Nsight Compute counter validation; device-side sampling; amortising one sort over multi-pass filters; partition-based grouping (three-way stable partition) as an alternative to radix sort; warp-level compaction with `__match_any_sync` to avoid global reordering altogether.

## References
1. NVIDIA, *CUDA C++ Programming Guide*, section "SIMT Architecture". https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. NVIDIA, *CUDA C++ Best Practices Guide*, section "Branching and Divergence". https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
3. J. Sartori and R. Kumar, "Branch and Data Herding: Reducing Control and Memory Divergence for Error-Tolerant GPU Applications," *IEEE Transactions on Multimedia*, vol. 15, no. 2, pp. 279–290, 2013. https://doi.org/10.1109/TMM.2012.2232647
4. H. Lin and C.-L. Wang, "On-GPU Thread-Data Remapping for Nested Branch Divergence," *Journal of Parallel and Distributed Computing*, vol. 139, pp. 75–86, 2020. https://doi.org/10.1016/j.jpdc.2020.02.003
5. P. Plebański, A. Kelm, and R. Kłopotek, "Mitigating Execution Divergence in GPGPU Computing through Dynamic Data Remapping," IEEE INFORMATICS 2024. https://doi.org/10.1109/Informatics62280.2024.10900832
6. NVIDIA, *CUB DeviceRadixSort* documentation. https://nvidia.github.io/cccl/cub/

*Verify every bibliographic entry against the publisher's page before submission, and cite only papers you have read.*
