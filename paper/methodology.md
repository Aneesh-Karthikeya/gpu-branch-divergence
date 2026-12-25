# Methodology and experiment checklist

## Workload variants (implemented)
- **Random:** independent uniform RGB values, giving about 3.00 paths per warp.
- **Clustered:** 64×64-pixel regions, each drawn from one dominant-channel category. Every warp is uniform (1.00 paths per warp).
- **Skewed:** 90% red-dominant pixels, with 5% green and 5% blue, placed independently. Entropy is low, but 97% of warps are mixed (about 2.62 paths per warp).
- **Branch work W:** each category runs W iterations of its own integer recurrence. W = 0 is the original light filter.

The seed (20261110) is fixed and stored in every CSV row.

## Experiment design
| Split | Sizes | Distributions | Work levels | Cases |
|---|---|---|---|---|
| Training (fit T) | 1920×1080 | all 3 | 0, 1, 2, 4, 8, 16, 32, 64, 128, 256 | 30 |
| Test (held out) | 640×480, 1280×720, 2560×1440, 3840×2160 | all 3 | 0, 16, 64, 256 | 48 |

## Benchmark checklist
- [x] Record GPU name, compute capability, CUDA driver/runtime and timestamp (written to every CSV).
- [ ] Record the laptop model, power mode, Windows build and `nvcc --version` in the paper.
- [x] Build with release optimisation (`-O3`).
- [x] Warm up for 300 ms so the GPU clocks settle.
- [x] Interleave direct and batch within each repetition.
- [x] 30 measured repetitions; report the median and standard deviation.
- [x] Include classify + sort + process in the batch total, and report each phase.
- [x] Check output equality against the CPU reference for every method and case.
- [x] Run several image sizes and category distributions.
- [x] Report kernel time and transfer time separately.
- [x] Fit the adaptive threshold on the training split only and evaluate it on the test split.
- [ ] Profile with Nsight Compute (branch efficiency, warp execution efficiency) if it is installed:
      `ncu --section WarpStateStats --section SourceCounters coa_divergence.exe 1920 1080 1 all random 64`
- [ ] Optional: repeat the full matrix on a second day or GPU and compare the fitted T.

## Suggested presentation demo
1. Explain warps and divergence with one slide, then show the three categories and the paths-per-warp table (random 3.0, skewed 2.6, clustered 1.0).
2. Run `.\coa_divergence.exe 1920 1080 30 all random 0`. Batch loses (sorting overhead, memory-bound kernel).
3. Run `.\coa_divergence.exe 1920 1080 30 all random 128`. Batch wins by about 2.2×. Point to the phase breakdown.
4. Run the same with `clustered`. No divergence, so direct wins even with heavy branches.
5. Open the dashboard: show the crossover chart, the divergence-penalty chart and the adaptive tab, and move T to show the trade-off.
6. Close with the conclusion: the hypothesis holds only *conditionally*, and the (P − 1)·W rule predicts when.
