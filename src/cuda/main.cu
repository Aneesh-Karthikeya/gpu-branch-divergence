// Sort-then-batch vs direct execution for GPU branch-divergence mitigation.
//
// Usage: coa_divergence.exe [width height reps [mode [distribution [work [threshold]]]]]
//   mode         all | direct | batch | adaptive          (default all)
//   distribution random | clustered | skewed              (default random)
//   work         per-branch refinement iterations, >= 0   (default 0 = original light filter)
//   threshold    adaptive policy threshold T              (default kDefaultThreshold)
//
// Writes results/raw/benchmark_<distribution>_<W>x<H>_w<work>.csv (relative to the working directory).

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t cuda_err_ = (call); \
    if (cuda_err_ != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                  << " : " << cudaGetErrorString(cuda_err_) << std::endl; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

struct Pixel { unsigned char r, g, b, a; };

// ---------------------------------------------------------------------------------------------
// Workload: content-adaptive colour filter with three data-dependent paths.
// ---------------------------------------------------------------------------------------------

__host__ __device__ inline int category(Pixel p) {
    // Deterministic tie-breaking: red, then green, then blue.
    if (p.r >= p.g && p.r >= p.b) return 0;
    if (p.g >= p.r && p.g >= p.b) return 1;
    return 2;
}

__host__ __device__ inline unsigned char boost(unsigned char v, int add) {
    int s = (int)v + add;
    return (unsigned char)(s > 255 ? 255 : s);
}
__host__ __device__ inline unsigned char damp(unsigned char v) { return (unsigned char)((int)v * 9 / 10); }

// Synthetic per-category refinement load ("work" iterations). Each category runs a structurally
// different integer recurrence, so the compiler cannot merge or predicate the three branch bodies:
// a warp holding k categories must execute k separate loops. The bodies are balanced to roughly six
// dependent 32-bit ALU operations each, so the paths cost about the same. Integer-only: CPU == GPU.
__host__ __device__ inline uint32_t refine(uint32_t x, int c, int work) {
    if (c == 0) {        // xorshift32
        for (int i = 0; i < work; ++i) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; }
    } else if (c == 1) { // LCG step + two multiply/xor-shift folds
        for (int i = 0; i < work; ++i) {
            x = x * 1664525u + 1013904223u; x ^= x >> 16; x *= 0x045D9F3Bu; x ^= x >> 13;
        }
    } else {             // rotate-add-multiply mix
        for (int i = 0; i < work; ++i) {
            x = ((x << 7) | (x >> 25)) + 0x9E3779B9u; x *= 0x85EBCA6Bu; x ^= x >> 15; x += x << 3;
        }
    }
    return x;
}

// work == 0 reproduces the original filter exactly: boost dominant channel by 20 (saturating),
// scale the other two by 0.9, keep alpha. work > 0 additionally adds a deterministic 0/1 dither,
// derived from the refinement recurrence, to the boosted channel.
__host__ __device__ inline Pixel transform_pixel(Pixel p, int c, int work) {
    int dither = 0;
    if (work > 0) {
        uint32_t seed = ((uint32_t)p.r << 24 | (uint32_t)p.g << 16 | (uint32_t)p.b << 8 | p.a) | 1u;
        dither = (int)(refine(seed, c, work) >> 31);
    }
    Pixel q = p;
    if (c == 0)      { q.r = boost(p.r, 20 + dither); q.g = damp(p.g); q.b = damp(p.b); }
    else if (c == 1) { q.g = boost(p.g, 20 + dither); q.r = damp(p.r); q.b = damp(p.b); }
    else             { q.b = boost(p.b, 20 + dither); q.r = damp(p.r); q.g = damp(p.g); }
    return q;
}

static void cpu_reference(const std::vector<Pixel>& in, std::vector<Pixel>& out, int work) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = transform_pixel(in[i], category(in[i]), work);
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

// Baseline: one thread per pixel, branch chosen by the pixel's own category (divergent warps).
__global__ void direct_kernel(const Pixel* __restrict__ in, Pixel* __restrict__ out, int n, int work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Pixel p = in[i];
        out[i] = transform_pixel(p, category(p), work);
    }
}

// Phase 1 of sort-then-batch: 1-byte category key + original index per pixel.
__global__ void classify_kernel(const Pixel* __restrict__ in, uint8_t* __restrict__ keys,
                                int* __restrict__ indices, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { keys[i] = (uint8_t)category(in[i]); indices[i] = i; }
}

// Phase 3: threads walk the category-sorted index list, so every warp (except at most two at the
// category boundaries) executes a single branch. Output is scattered back to the original position.
__global__ void grouped_process_kernel(const Pixel* __restrict__ in, Pixel* __restrict__ out,
                                       const uint8_t* __restrict__ sortedKeys,
                                       const int* __restrict__ sortedIndices, int n, int work) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos < n) {
        int original = sortedIndices[pos];
        out[original] = transform_pixel(in[original], sortedKeys[pos], work);
    }
}

// ---------------------------------------------------------------------------------------------
// Input generation
// ---------------------------------------------------------------------------------------------

static const unsigned kSeed = 20261110;
static const int kRegion = 64;  // clustered: side length of each square colour region, in pixels
// Adaptive policy threshold T: choose batch iff (paths_per_warp - 1) * work > T.
// Calibrated on the training split (1920x1080 work sweep, see src/python/analyze.py), not on the test matrix.
// On the RTX 4060 Laptop GPU this gave T = 58 (run_all.ps1 recalibrates and passes T explicitly).
static const double kDefaultThreshold = 58.0;

// One pixel whose dominant channel is guaranteed to be category c (dominant 128..255, others smaller).
static Pixel pixel_of_category(std::mt19937& rng, int c) {
    std::uniform_int_distribution<int> hi(128, 255);
    int d = hi(rng);
    std::uniform_int_distribution<int> lo(0, d - 1);
    unsigned char dom = (unsigned char)d;
    unsigned char o1 = (unsigned char)lo(rng), o2 = (unsigned char)lo(rng);
    if (c == 0) return Pixel{dom, o1, o2, 255};
    if (c == 1) return Pixel{o1, dom, o2, 255};
    return Pixel{o1, o2, dom, 255};
}

//   random    - independent uniform RGB values
//   clustered - kRegion x kRegion squares, each from one dominant-channel category
//   skewed    - 90% red-dominant, remaining 10% split evenly between green and blue
static std::vector<Pixel> make_input(int width, int height, const std::string& distribution) {
    const size_t n = (size_t)width * height;
    std::mt19937 rng(kSeed);
    std::vector<Pixel> v(n);
    if (distribution == "clustered") {
        const int rx = (width + kRegion - 1) / kRegion, ry = (height + kRegion - 1) / kRegion;
        std::uniform_int_distribution<int> cat(0, 2);
        std::vector<int> regionCat((size_t)rx * ry);
        for (auto& c : regionCat) c = cat(rng);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                v[(size_t)y * width + x] = pixel_of_category(rng, regionCat[(y / kRegion) * rx + x / kRegion]);
    } else if (distribution == "skewed") {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (size_t i = 0; i < n; ++i) {
            double p = u(rng);
            v[i] = pixel_of_category(rng, p < 0.90 ? 0 : (p < 0.95 ? 1 : 2));
        }
    } else {
        std::uniform_int_distribution<int> d(0, 255);
        for (size_t i = 0; i < n; ++i)
            v[i] = Pixel{(unsigned char)d(rng), (unsigned char)d(rng), (unsigned char)d(rng), 255};
    }
    return v;
}

// ---------------------------------------------------------------------------------------------
// Statistics and divergence predictors
// ---------------------------------------------------------------------------------------------

static double median(std::vector<double> v) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}
static double stddev(const std::vector<double>& v) {
    if (v.size() < 2) return 0;
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size(), s = 0;
    for (double x : v) s += (x - mean) * (x - mean);
    return std::sqrt(s / (v.size() - 1));
}

static long long mismatches(const std::vector<Pixel>& a, const std::vector<Pixel>& b) {
    if (a.size() != b.size()) return (long long)std::max(a.size(), b.size());
    long long bad = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].r != b[i].r || a[i].g != b[i].g || a[i].b != b[i].b || a[i].a != b[i].a) ++bad;
    return bad;
}

// Normalized Shannon entropy of the global category histogram (sampled). Ignores spatial layout.
static double sample_entropy(const std::vector<Pixel>& input) {
    const size_t stride = std::max<size_t>(1, input.size() / 4096);
    long long counts[3] = {0, 0, 0}, total = 0;
    for (size_t i = 0; i < input.size(); i += stride) { counts[category(input[i])]++; total++; }
    double h = 0.0;
    for (int i = 0; i < 3; ++i) if (counts[i]) {
        double p = (double)counts[i] / total;
        h -= p * std::log2(p);
    }
    return h / std::log2(3.0);
}

// Warp-level predictors over sampled 32-pixel warps (consecutive pixels, as scheduled by direct_kernel):
//   mixedFraction - fraction of warps with more than one category
//   pathsPerWarp  - mean number of distinct categories (= branch paths executed) per warp, in [1, 3]
struct WarpStats { double mixedFraction = 0, pathsPerWarp = 1; };
static WarpStats sample_warps(const std::vector<Pixel>& input, size_t maxSamples = 4096) {
    WarpStats s;
    const size_t warps = input.size() / 32;
    if (warps == 0) return s;
    const size_t stride = std::max<size_t>(1, warps / maxSamples);
    long long mixed = 0, paths = 0, total = 0;
    for (size_t w = 0; w < warps; w += stride) {
        bool seen[3] = {false, false, false};
        int p = 0;
        for (int k = 0; k < 32 && p < 3; ++k) {  // stop early once all three paths are present
            int c = category(input[w * 32 + k]);
            if (!seen[c]) { seen[c] = true; ++p; }
        }
        paths += p; mixed += p > 1; total++;
    }
    s.mixedFraction = (double)mixed / total;
    s.pathsPerWarp = (double)paths / total;
    return s;
}

// ---------------------------------------------------------------------------------------------
// GPU methods
// ---------------------------------------------------------------------------------------------

struct Timing { double median_ms = -1, std_ms = 0; };
struct BatchTiming { Timing total; double classify_ms = -1, sort_ms = -1, process_ms = -1; };

// Owns all device buffers and CUDA events for both GPU methods, allocated once outside any timed
// region. Each *_once() call launches one complete method and returns its CUDA-event time.
// Batch = classify -> CUB radix sort of (key, index) pairs over only the low 2 key bits -> grouped process.
class GpuRunner {
public:
    GpuRunner(const Pixel* in, Pixel* out, int n, int work)
        : in_(in), out_(out), n_(n), work_(work), blocks_((n + kThreads - 1) / kThreads) {
        CUDA_CHECK(cudaMalloc(&kIn_, n)); CUDA_CHECK(cudaMalloc(&kOut_, n));
        CUDA_CHECK(cudaMalloc(&iIn_, (size_t)n * sizeof(int))); CUDA_CHECK(cudaMalloc(&iOut_, (size_t)n * sizeof(int)));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes_, kIn_, kOut_, iIn_, iOut_, n, 0, 2));
        CUDA_CHECK(cudaMalloc(&temp_, tempBytes_));
        for (auto& ev : e_) CUDA_CHECK(cudaEventCreate(&ev));
    }
    ~GpuRunner() {
        for (auto& ev : e_) cudaEventDestroy(ev);
        cudaFree(kIn_); cudaFree(kOut_); cudaFree(iIn_); cudaFree(iOut_); cudaFree(temp_);
    }
    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    float direct_once() {
        CUDA_CHECK(cudaEventRecord(e_[0]));
        direct_kernel<<<blocks_, kThreads>>>(in_, out_, n_, work_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e_[1])); CUDA_CHECK(cudaEventSynchronize(e_[1]));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e_[0], e_[1]));
        return ms;
    }
    // Writes classify, sort, process and total milliseconds into t[0..3].
    void batch_once(float t[4]) {
        CUDA_CHECK(cudaEventRecord(e_[0]));
        classify_kernel<<<blocks_, kThreads>>>(in_, kIn_, iIn_, n_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e_[1]));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp_, tempBytes_, kIn_, kOut_, iIn_, iOut_, n_, 0, 2));
        CUDA_CHECK(cudaEventRecord(e_[2]));
        grouped_process_kernel<<<blocks_, kThreads>>>(in_, out_, kOut_, iOut_, n_, work_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e_[3])); CUDA_CHECK(cudaEventSynchronize(e_[3]));
        CUDA_CHECK(cudaEventElapsedTime(&t[0], e_[0], e_[1])); CUDA_CHECK(cudaEventElapsedTime(&t[1], e_[1], e_[2]));
        CUDA_CHECK(cudaEventElapsedTime(&t[2], e_[2], e_[3])); CUDA_CHECK(cudaEventElapsedTime(&t[3], e_[0], e_[3]));
    }
    // Laptop GPUs change clocks with sustained load (DVFS). Run the requested methods for a fixed
    // wall-clock period first so that measurements start from a steady clock state.
    void warmup(bool direct, bool batch, double ms) {
        float t[4];
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 3 || std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t0).count() < ms; ++i) {
            if (direct) direct_once();
            if (batch) batch_once(t);
        }
    }

private:
    static constexpr int kThreads = 256;
    const Pixel* in_; Pixel* out_; int n_, work_, blocks_;
    uint8_t *kIn_ = nullptr, *kOut_ = nullptr; int *iIn_ = nullptr, *iOut_ = nullptr;
    void* temp_ = nullptr; size_t tempBytes_ = 0;
    cudaEvent_t e_[4];
};

static void copy_out(std::vector<Pixel>& host, const Pixel* dOut, int n) {
    host.resize(n);
    CUDA_CHECK(cudaMemcpy(host.data(), dOut, (size_t)n * sizeof(Pixel), cudaMemcpyDeviceToHost));
}

static std::string version_str(int v) { return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10); }

// ---------------------------------------------------------------------------------------------

int main(int argc, char** argv) {
    int width = argc > 1 ? std::atoi(argv[1]) : 1920;
    int height = argc > 2 ? std::atoi(argv[2]) : 1080;
    int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    std::string mode = argc > 4 ? argv[4] : "all";
    std::string distribution = argc > 5 ? argv[5] : "random";
    int work = argc > 6 ? std::atoi(argv[6]) : 0;
    double threshold = argc > 7 ? std::atof(argv[7]) : kDefaultThreshold;
    bool validMode = mode == "all" || mode == "direct" || mode == "batch" || mode == "adaptive";
    bool validDist = distribution == "random" || distribution == "clustered" || distribution == "skewed";
    if (width <= 0 || height <= 0 || reps <= 0 || work < 0 || !validMode || !validDist ||
        (long long)width * height > INT_MAX / 4) {
        std::cerr << "Usage: coa_divergence.exe [width height repetitions [all|direct|batch|adaptive "
                     "[random|clustered|skewed [work>=0 [threshold]]]]]\n";
        return 1;
    }
    const int n = width * height;
    const size_t bytes = (size_t)n * sizeof(Pixel);

    auto input = make_input(width, height, distribution);
    const double entropy = sample_entropy(input);
    const WarpStats ws = sample_warps(input);

    std::vector<Pixel> cpuOut, gpuOut;
    auto t0 = std::chrono::steady_clock::now();
    cpu_reference(input, cpuOut, work);
    double cpuTime = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    int device = 0, drv = 0, rt = 0; cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device)); CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    CUDA_CHECK(cudaDriverGetVersion(&drv)); CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "GPU: " << prop.name << " | CC " << prop.major << "." << prop.minor
              << " | CUDA driver " << version_str(drv) << ", runtime " << version_str(rt) << "\n";
    std::cout << "Image: " << width << "x" << height << " (" << n << " px), reps=" << reps
              << ", work=" << work << "\n";
    std::cout << "Distribution: " << distribution << " (seed " << kSeed << ") | entropy=" << entropy
              << " | mixed warps=" << ws.mixedFraction * 100.0 << "% | paths/warp=" << ws.pathsPerWarp << "\n";
    std::cout << "CPU reference: " << cpuTime << " ms (single-thread, single run; not comparable to GPU kernel time)\n";

    Pixel *dIn = nullptr, *dOut = nullptr;
    CUDA_CHECK(cudaMalloc(&dIn, bytes)); CUDA_CHECK(cudaMalloc(&dOut, bytes));
    cudaEvent_t a, b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    float h2d = 0, d2h = 0;
    CUDA_CHECK(cudaEventRecord(a));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&h2d, a, b));

    // Adaptive decision (host side, before any GPU work). Policy: direct cost grows with
    // (paths/warp) x work while batch pays ~1 path plus a per-pixel classify+sort+scatter overhead.
    // Choose batch iff (paths/warp - 1) * work > T. A cheap 256-warp probe is used; the 4096-warp
    // statistics above are only for reporting.
    auto d0 = std::chrono::steady_clock::now();
    const WarpStats probe = sample_warps(input, 256);
    const bool chooseBatch = (probe.pathsPerWarp - 1.0) * work > threshold;
    const double decisionMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
    const std::string choice = chooseBatch ? "batch" : "direct";

    const bool doDirect = mode == "all" || mode == "direct" || (mode == "adaptive" && !chooseBatch);
    const bool doBatch = mode == "all" || mode == "batch" || (mode == "adaptive" && chooseBatch);

    Timing direct; BatchTiming batch;
    long long directBad = -1, batchBad = -1, adaptiveBad = -1;
    {
        GpuRunner gpu(dIn, dOut, n, work);
        gpu.warmup(doDirect, doBatch, 300.0);

        // Interleave the methods rep by rep so both see the same clock/thermal conditions.
        std::vector<double> td, tc, ts, tp, tt;
        float t[4];
        for (int r = 0; r < reps; ++r) {
            if (doDirect) td.push_back(gpu.direct_once());
            if (doBatch) {
                gpu.batch_once(t);
                tc.push_back(t[0]); ts.push_back(t[1]); tp.push_back(t[2]); tt.push_back(t[3]);
            }
        }
        if (doDirect) direct = {median(td), stddev(td)};
        if (doBatch) {
            batch.total = {median(tt), stddev(tt)};
            batch.classify_ms = median(tc); batch.sort_ms = median(ts); batch.process_ms = median(tp);
        }

        // Correctness: clear the output, run each method once more, compare with the CPU reference.
        if (doDirect) {
            CUDA_CHECK(cudaMemset(dOut, 0, bytes));
            gpu.direct_once();
            CUDA_CHECK(cudaEventRecord(a)); copy_out(gpuOut, dOut, n);
            CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
            CUDA_CHECK(cudaEventElapsedTime(&d2h, a, b));
            directBad = mismatches(cpuOut, gpuOut);
            std::cout << "GPU direct:          " << direct.median_ms << " ms (sd " << direct.std_ms
                      << ") | mismatches=" << directBad << "\n";
        }
        if (doBatch) {
            CUDA_CHECK(cudaMemset(dOut, 0, bytes));
            gpu.batch_once(t);
            CUDA_CHECK(cudaEventRecord(a)); copy_out(gpuOut, dOut, n);
            CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
            CUDA_CHECK(cudaEventElapsedTime(&d2h, a, b));
            batchBad = mismatches(cpuOut, gpuOut);
            std::cout << "GPU sort-then-batch: " << batch.total.median_ms << " ms (sd " << batch.total.std_ms
                      << ") = classify " << batch.classify_ms << " + sort " << batch.sort_ms
                      << " + process " << batch.process_ms << " | mismatches=" << batchBad << "\n";
        }
    }

    double adaptiveTime = -1;
    std::string adaptiveChoice = "none";
    if (mode == "all" || mode == "adaptive") {
        adaptiveChoice = choice;
        adaptiveTime = chooseBatch ? batch.total.median_ms : direct.median_ms;
        adaptiveBad = chooseBatch ? batchBad : directBad;
        std::cout << "Adaptive (T=" << threshold << "): chose " << choice << " | time=" << adaptiveTime
                  << " ms (+ " << decisionMs << " ms host decision) | mismatches=" << adaptiveBad << "\n";
    }
    std::cout << "Transfers: H2D " << h2d << " ms, D2H " << d2h << " ms (excluded from kernel timings)\n";

    std::filesystem::create_directories("results/raw");
    std::string path = "results/raw/benchmark_" + distribution + "_" + std::to_string(width) + "x" +
                       std::to_string(height) + "_w" + std::to_string(work) + ".csv";
    std::time_t now = std::time(nullptr);
    char stamp[32]; std::strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
    std::ofstream csv(path);
    csv << std::setprecision(6);
    csv << "width,height,pixels,repetitions,distribution,seed,work,gpu,compute_capability,cuda_driver,"
           "cuda_runtime,cpu_ms,h2d_ms,d2h_ms,direct_ms,direct_std_ms,batch_ms,batch_std_ms,classify_ms,"
           "sort_ms,process_ms,adaptive_ms,adaptive_choice,adaptive_threshold,adaptive_decision_ms,"
           "direct_mismatches,batch_mismatches,adaptive_mismatches,entropy,warp_mixed_fraction,"
           "paths_per_warp,timestamp\n";
    csv << width << "," << height << "," << n << "," << reps << "," << distribution << "," << kSeed << ","
        << work << ",\"" << prop.name << "\"," << prop.major << "." << prop.minor << ","
        << version_str(drv) << "," << version_str(rt) << "," << cpuTime << "," << h2d << "," << d2h << ","
        << direct.median_ms << "," << direct.std_ms << "," << batch.total.median_ms << ","
        << batch.total.std_ms << "," << batch.classify_ms << "," << batch.sort_ms << ","
        << batch.process_ms << "," << adaptiveTime << "," << adaptiveChoice << "," << threshold << ","
        << (adaptiveChoice == "none" ? -1.0 : decisionMs) << "," << directBad << "," << batchBad << "," << adaptiveBad << "," << entropy << ","
        << ws.mixedFraction << "," << ws.pathsPerWarp << "," << stamp << "\n";
    csv.close();
    std::cout << "CSV saved: " << path << "\n";

    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dOut));
    return (directBad > 0 || batchBad > 0 || adaptiveBad > 0) ? 2 : 0;
}
