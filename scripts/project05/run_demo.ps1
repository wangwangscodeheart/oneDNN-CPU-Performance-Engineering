param(
    [string]$Root = "",
    [string]$BuildDir = "build/win-release",
    [string]$BaselineDll = "",
    [int]$Threads = 8,
    [string]$AffinityMask = "0x5555",
    [int]$Iters = 10,
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

if ($Root -eq "") {
    $Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
if ($OutDir -ne "") {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $OutDir = (Resolve-Path -LiteralPath $OutDir).Path
}

$optDll = Join-Path $Root (Join-Path $BuildDir "src\Release\dnnl.dll")
if (-not (Test-Path -LiteralPath $optDll)) {
    throw "Optimized oneDNN library not found: $optDll. Build oneDNN Release first (see docs/project05/README.md)."
}

$baseCommit = "4db284662a37cf46401655b5ee99391d9de52c00"
if ($BaselineDll -eq "") {
    $autoBase = Join-Path $Root "build\baseline-v3.14.2\dnnl.dll"
    $builtBase = Join-Path $Root "build\demo-baseline-build\src\Release\dnnl.dll"
    if (Test-Path -LiteralPath $autoBase) {
        $BaselineDll = $autoBase
    } elseif (Test-Path -LiteralPath $builtBase) {
        $BaselineDll = $builtBase
    } else {
        $baseSrc = Join-Path $Root "build\demo-baseline-src"
        $baseBuild = Join-Path $Root "build\demo-baseline-build"
        if (-not (Test-Path -LiteralPath (Join-Path $baseSrc "CMakeLists.txt"))) {
            if (Test-Path -LiteralPath $baseSrc) {
                throw "Baseline source directory exists but is incomplete: $baseSrc. Remove it and rerun."
            }
            & git -C $Root worktree add --detach $baseSrc $baseCommit
            if ($LASTEXITCODE -ne 0) { throw "git worktree add failed" }
        }
        & cmake -S $baseSrc -B $baseBuild -G "Visual Studio 17 2022" -A x64 `
            -DCMAKE_BUILD_TYPE=Release -DONEDNN_BUILD_TESTS=OFF `
            -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_GPU_RUNTIME=NONE `
            -DONEDNN_CPU_RUNTIME=OMP -DONEDNN_LIBRARY_TYPE=SHARED
        if ($LASTEXITCODE -ne 0) { throw "baseline CMake configure failed" }
        & cmake --build $baseBuild --config Release --target dnnl
        if ($LASTEXITCODE -ne 0) { throw "baseline oneDNN build failed" }
        $BaselineDll = $builtBase
    }
}
if (-not (Test-Path -LiteralPath $BaselineDll)) {
    throw "Baseline oneDNN library not found: $BaselineDll"
}
$BaselineDll = (Resolve-Path -LiteralPath $BaselineDll).Path

$demoSrc = Join-Path $Root "tools\project05\demo"
$demoBuild = Join-Path $Root "build\tools\demo"
$optBuildAbs = Join-Path $Root $BuildDir
if (-not (Test-Path -LiteralPath (Join-Path $optBuildAbs "CMakeCache.txt"))) {
    throw "oneDNN build directory is not configured: $optBuildAbs"
}
& cmake -S $demoSrc -B $demoBuild -G "Visual Studio 17 2022" -A x64 `
    "-DONEDNN_ROOT=$Root" "-DONEDNN_BUILD_DIR=$optBuildAbs"
if ($LASTEXITCODE -ne 0) { throw "demo CMake configure failed" }
& cmake --build $demoBuild --config Release
if ($LASTEXITCODE -ne 0) { throw "demo build failed" }
$demoExe = Join-Path $demoBuild "Release\project05_demo.exe"
if (-not (Test-Path -LiteralPath $demoExe)) { throw "demo executable not found: $demoExe" }

$runBase = Join-Path $Root "build\tools\demo-run\baseline"
$runOpt = Join-Path $Root "build\tools\demo-run\optimized"
New-Item -ItemType Directory -Force -Path $runBase, $runOpt | Out-Null
Copy-Item -Force -LiteralPath $demoExe -Destination (Join-Path $runBase "project05_demo.exe")
Copy-Item -Force -LiteralPath $demoExe -Destination (Join-Path $runOpt "project05_demo.exe")
Copy-Item -Force -LiteralPath $BaselineDll -Destination (Join-Path $runBase "dnnl.dll")
Copy-Item -Force -LiteralPath $optDll -Destination (Join-Path $runOpt "dnnl.dll")
$baseExe = Join-Path $runBase "project05_demo.exe"
$optExe = Join-Path $runOpt "project05_demo.exe"

$baseHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $runBase "dnnl.dll")).Hash
$optHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $runOpt "dnnl.dll")).Hash

$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$maskValue = [int64]0
if ($AffinityMask -ne "" -and $AffinityMask -ne "0") {
    try {
        $maskText = $AffinityMask
        if ($maskText -match "^0[xX]([0-9a-fA-F]+)$") {
            $maskValue = [Convert]::ToInt64($Matches[1], 16)
        } else {
            $maskValue = [int64]$AffinityMask
        }
    } catch {
        $maskValue = 0
    }
}

$outLines = New-Object System.Collections.Generic.List[string]
function Emit([string]$line) {
    Write-Output $line
    $script:outLines.Add($line) | Out-Null
}

function Parse-DemoRun($lines) {
    $row = $null
    $policy = "NOT_APPLICABLE"
    $policyLine = ""
    $infoLine = ""
    foreach ($raw in $lines) {
        $s = [string]$raw
        if ($s -like "DEMO_INFO *") { $infoLine = $s }
        if ($s -like "DEMO_RUN *") {
            if ($s -match "shape=(\S+) impl=(\S+) scratchpad_bytes=(\d+) iters=(\d+) min_ms=([0-9.]+) avg_ms=([0-9.]+) max_ms=([0-9.]+) max_abs=(\S+) max_rel=(\S+) max_tol_ratio=(\S+) correctness=(\S+) repeat_bitwise=(\d+) inputs_unchanged=(\d+)") {
                $row = [pscustomobject]@{
                    shape = $Matches[1]; impl = $Matches[2]; scratchpad = [int64]$Matches[3];
                    iters = [int]$Matches[4]; min_ms = [double]$Matches[5]; avg_ms = [double]$Matches[6];
                    max_ms = [double]$Matches[7]; max_abs = $Matches[8]; max_rel = $Matches[9];
                    max_tol_ratio = $Matches[10]; correctness = $Matches[11];
                    repeat_bitwise = [int]$Matches[12]; inputs_unchanged = [int]$Matches[13]
                }
            }
        }
        if ($s -match "avx2_f32_plain_b_copy:(enabled|fallback)") {
            $policy = $Matches[1].ToUpperInvariant()
            $idx = $s.IndexOf("avx2_f32_plain_b_copy:")
            $policyLine = $s.Substring($idx)
        }
    }
    return [pscustomobject]@{ info = $infoLine; row = $row; policy = $policy; policy_line = $policyLine }
}

function Invoke-Demo([string]$exe, [int]$M, [int]$K, [int]$N, [int]$iters, [bool]$verbose) {
    if ($verbose) { $env:ONEDNN_VERBOSE = "dispatch" } else { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue }
    $output = & $exe run $M $K $N $iters 2>&1
    $rc = $LASTEXITCODE
    $lines = @($output | ForEach-Object { [string]$_ })
    return [pscustomobject]@{ rc = $rc; parsed = (Parse-DemoRun $lines) }
}

$workloads = @(
    @{ name = "target_positive"; M = 32; K = 4096; N = 4104; note = "stable positive target (large B, compact copy path enabled)" },
    @{ name = "historical_negative_fallback"; M = 2; K = 2048; N = 2304; note = "historical negative under M2 policy; cost gate now preserves upstream direct path" },
    @{ name = "non_target_unchanged"; M = 64; K = 2048; N = 2048; note = "non-target power-of-two N; existing upstream path, new policy not applicable" }
)

try {
    $env:OMP_NUM_THREADS = [string]$Threads
    if ($maskValue -gt 0) {
        try { $proc.ProcessorAffinity = [IntPtr]$maskValue } catch {
            Emit ("WARN affinity mask could not be applied; running unpinned: " + $_.Exception.Message)
            $maskValue = 0
        }
    }

    Emit "=== PROJECT 05 reproducible demo (not the formal benchmark) ==="
    Emit ("workspace_root=" + $Root)
    Emit ("optimized_build=" + $BuildDir)
    Emit ("optimized_dnnl_sha256=" + $optHash)
    Emit ("baseline_dnnl_sha256=" + $baseHash)
    Emit ("threads=" + $Threads + " affinity_mask=" + ("0x{0:X}" -f $maskValue) + " iters=" + $Iters)

    $infoPrinted = $false
    $failures = @()
    foreach ($w in $workloads) {
        $M = [int]$w.M; $K = [int]$w.K; $N = [int]$w.N
        $baseRes = Invoke-Demo $baseExe $M $K $N $Iters $false
        $optRes = Invoke-Demo $optExe $M $K $N $Iters $true
        if (-not $infoPrinted -and $optRes.parsed.info -ne "") {
            Emit $optRes.parsed.info
            $infoPrinted = $true
        }
        if ($baseRes.rc -ne 0) { $failures += ("baseline_" + $w.name) }
        if ($optRes.rc -ne 0) { $failures += ("optimized_" + $w.name) }
        $br = $baseRes.parsed.row
        $or = $optRes.parsed.row
        if ($null -eq $br -or $null -eq $or) {
            Emit ("DEMO_RESULT workload=" + $w.name + " status=ERROR")
            $failures += ("parse_" + $w.name)
            continue
        }
        $speedup = $br.min_ms / $or.min_ms
        Emit ("----------------------------------------------------------------")
        Emit ("workload=" + $w.name + " shape=" + $w.M.ToString() + "x" + $w.K.ToString() + ":" + $w.K.ToString() + "x" + $w.N.ToString() + " note=" + $w.note)
        Emit ("baseline  impl=" + $br.impl + " scratchpad_bytes=" + $br.scratchpad + " min_ms=" + $br.min_ms.ToString("F4") + " avg_ms=" + $br.avg_ms.ToString("F4") + " correctness=" + $br.correctness)
        Emit ("optimized impl=" + $or.impl + " scratchpad_bytes=" + $or.scratchpad + " min_ms=" + $or.min_ms.ToString("F4") + " avg_ms=" + $or.avg_ms.ToString("F4") + " correctness=" + $or.correctness + " repeat_bitwise=" + $or.repeat_bitwise + " inputs_unchanged=" + $or.inputs_unchanged + " max_tol_ratio=" + $or.max_tol_ratio)
        Emit ("policy=" + $optRes.parsed.policy + " speedup_min=" + $speedup.ToString("F3") + "x")
        if ($optRes.parsed.policy_line -ne "") { Emit ("policy_line=" + $optRes.parsed.policy_line) }
        if ($or.correctness -ne "PASS" -or $br.correctness -ne "PASS") { $failures += ("correctness_" + $w.name) }
    }
    Emit "----------------------------------------------------------------"
    if ($failures.Count -gt 0) {
        Emit ("DEMO_STATUS=FAIL failures=" + ($failures -join ","))
    } else {
        Emit "DEMO_STATUS=PASS"
    }
    Emit "Note: this demo is an illustrative single-run comparison; formal performance evidence is in docs/project05/DELIVERY_REPORT.md and docs/project05/PERFORMANCE.md."
} finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}

if ($OutDir -ne "") {
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines((Join-Path $OutDir "demo_results.txt"), $outLines, $enc)
}
if ($failures.Count -gt 0) { exit 1 }
exit 0
