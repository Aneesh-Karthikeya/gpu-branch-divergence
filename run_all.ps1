# One-click pipeline for the COA divergence project:
#   build -> training sweep (1920x1080, work 0..256) -> calibrate adaptive threshold T
#   -> held-out test matrix (4 other sizes x 3 distributions x 4 work levels, using T)
#   -> correctness/consistency checks -> graphs + results/summary.md -> dashboard
#
#   .\run_all.ps1                  # reuse existing results if complete, else run everything
#   .\run_all.ps1 -Fresh           # always rebuild and re-run all benchmarks (replaces the results the paper uses)
#   .\run_all.ps1 -SkipBuild       # reuse coa_divergence.exe
#   .\run_all.ps1 -NoDashboard     # stop after the analysis
#   .\run_all.ps1 -Reps 50 -Arch sm_86
param(
    [int]$Reps = 30,
    [string]$Arch = "sm_89",
    [switch]$SkipBuild,
    [switch]$NoDashboard,
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($msg) { Write-Host "`n== $msg ==" -ForegroundColor Cyan }
function Invoke-Bench($w, $h, $dist, $work, $threshold) {
    $benchArgs = @($w, $h, $Reps, "all", $dist, $work)
    if ($null -ne $threshold) { $benchArgs += $threshold }
    $out = & .\coa_divergence.exe @benchArgs
    if ($LASTEXITCODE -ne 0) { $out | Write-Host; throw "Benchmark failed: $dist ${w}x$h work=$work" }
    $line = ($out | Select-String "Adaptive").ToString() -replace "^Adaptive \(T=[^)]*\): ", ""
    Write-Host ("  {0,-9} {1,4}x{2,-4} work={3,-3}  {4}" -f $dist, $w, $h, $work, $line)
}

# The paper's numbers come from one specific benchmark run, and every new run gives slightly different
# timings. So by default a complete existing result set (30 training + 48 test CSVs) is reused and only
# the checks, graphs and dashboard run. Use -Fresh to re-benchmark.
$expected = 30 + 48
$existing = @(Get-ChildItem results\raw\benchmark_*_w*.csv -ErrorAction SilentlyContinue).Count
$reuse = (-not $Fresh) -and ($existing -ge $expected)

# ---------------------------------------------------------------------------------------- build
if (-not $SkipBuild -and -not $reuse) {
    Step "Building"
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        # nvcc needs the 64-bit MSVC environment. Find Visual Studio / Build Tools via vswhere.
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        $vs = $null
        if (Test-Path $vswhere) {
            $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        }
        if (-not $vs) { $vs = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools" }
        if (-not (Test-Path "$vs\Common7\Tools\Launch-VsDevShell.ps1")) { throw "Visual Studio C++ build tools not found" }
        & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
    }
    nvcc -O3 -std=c++17 "-arch=$Arch" -Xcompiler "/Zc:preprocessor" src\cuda\main.cu -o coa_divergence.exe
    if ($LASTEXITCODE -ne 0) { throw "Build failed" }
}
if (-not $reuse -and -not (Test-Path .\coa_divergence.exe)) { throw "coa_divergence.exe not found; run without -SkipBuild" }

# VS Code may have activated the project's .venv. Packages can't be installed there (the project path
# is too long for Windows), so use the normal Python install instead.
if ($env:VIRTUAL_ENV) {
    $env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notlike "$($env:VIRTUAL_ENV)*" }) -join ';'
    Remove-Item Env:VIRTUAL_ENV
}
Step "Python packages"
python -m pip install -q --disable-pip-version-check -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

if ($reuse) {
    Step "Reusing the $existing existing benchmark results (run .\run_all.ps1 -Fresh to re-benchmark)"
} else {
# Start from a clean result set so stale CSVs from older runs never mix into the analysis.
New-Item -ItemType Directory -Force results\raw, results\graphs | Out-Null
Remove-Item results\raw\*.csv -ErrorAction SilentlyContinue

$dists = "random", "clustered", "skewed"

# ---------------------------------------------------------------------------------------- training
Step "Training sweep: 1920x1080, work 0..256"
foreach ($d in $dists) {
    foreach ($work in 0, 1, 2, 4, 8, 16, 32, 64, 128, 256) { Invoke-Bench 1920 1080 $d $work $null }
}

Step "Calibrating adaptive threshold on the training split"
$T = (python src\python\analyze.py --calibrate | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0) { throw "Calibration failed" }
Write-Host "  T = $T"

# ---------------------------------------------------------------------------------------- test
Step "Held-out test matrix (adaptive uses T = $T)"
$sizes = @(@(640, 480), @(1280, 720), @(2560, 1440), @(3840, 2160))
foreach ($d in $dists) {
    foreach ($s in $sizes) {
        foreach ($work in 0, 16, 64, 256) { Invoke-Bench $s[0] $s[1] $d $work $T }
    }
}
}

# ---------------------------------------------------------------------------------------- analysis
Step "Correctness and consistency checks"
python tests\check_results.py
if ($LASTEXITCODE -ne 0) { throw "Result checks failed" }

Step "Graphs and summary"
python src\python\analyze.py
if ($LASTEXITCODE -ne 0) { throw "Analysis failed" }

# Every picture in images\ -> results\image\<name>_explained.png (RGB categories, warps, adaptive rule).
$pics = @(Get-ChildItem images\* -Include *.png, *.jpg, *.jpeg, *.bmp -ErrorAction SilentlyContinue)
if ($pics.Count -gt 0) {
    Step "Explained output pictures for images\ ($($pics.Count))"
    foreach ($p in $pics) {
        python src\python\image_demo.py $p.FullName | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "Image demo failed: $($p.Name)" }
    }
}

if (-not $NoDashboard) {
    Step "Dashboard (press Ctrl+C here to stop it)"
    python -m streamlit run dashboard\app.py
}
