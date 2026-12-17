param(
    [string]$Workspace = "D:\oneDNN-CPU-Performance-Engineering",
    [string]$AsanBuildDir = "D:\oneDNN-CPU-Performance-Engineering\build\win-asan",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m3\asan",
    [string]$VsDevInstall = "D:\新言的vs2022"
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$linkerLine = Select-String -Path (Join-Path $AsanBuildDir "CMakeCache.txt") -Pattern "^CMAKE_LINKER:FILEPATH=(.+)$" | Select-Object -First 1
if (-not $linkerLine) { throw "Cannot locate CMAKE_LINKER in ASan CMakeCache" }
$linkerPath = $linkerLine.Matches[0].Groups[1].Value
$toolDir = Split-Path -Parent $linkerPath
$dumpbin = Join-Path $toolDir "dumpbin.exe"
$asanRtDll = Join-Path $toolDir "clang_rt.asan_dynamic-x86_64.dll"
if (-not (Test-Path $dumpbin)) { throw "dumpbin not found at $dumpbin" }
if (-not (Test-Path $asanRtDll)) { throw "ASan runtime DLL not found at $asanRtDll" }

$report = @()
$failures = @()
function Invoke-Capture([string]$exe, [string[]]$runArgs) {
    $out = & $exe @runArgs 2>&1
    $rc = $LASTEXITCODE
    $text = (@($out | ForEach-Object { [string]$_ }) -join "`n")
    return [pscustomobject]@{ Rc = $rc; Text = $text }
}

# 1. Existing ASan build artifact verification
$cacheFlags = @(Select-String -Path (Join-Path $AsanBuildDir "CMakeCache.txt") -Pattern "^CMAKE_(CXX_FLAGS|EXE_LINKER_FLAGS|SHARED_LINKER_FLAGS):" | ForEach-Object { $_.Line })
$dnImports = (& $dumpbin /nologo /imports (Join-Path $AsanBuildDir "src\Release\dnnl.dll") 2>&1 | Out-String)
$benchImports = (& $dumpbin /nologo /imports (Join-Path $AsanBuildDir "tests\benchdnn\Release\benchdnn.exe") 2>&1 | Out-String)
$dnDeps = (& $dumpbin /nologo /dependents (Join-Path $AsanBuildDir "src\Release\dnnl.dll") 2>&1 | Out-String)
$relUtils = (& $dumpbin /nologo /relocations (Join-Path $AsanBuildDir "src\cpu\x64\dnnl_cpu_x64.dir\Release\brgemm_matmul_utils.obj") 2>&1 | Select-String -Pattern "__asan" | Measure-Object).Count
$relMatmul = (& $dumpbin /nologo /relocations (Join-Path $AsanBuildDir "src\cpu\x64\dnnl_cpu_x64.dir\Release\brgemm_matmul.obj") 2>&1 | Select-String -Pattern "__asan" | Measure-Object).Count
$relCopy = (& $dumpbin /nologo /relocations (Join-Path $AsanBuildDir "src\cpu\x64\dnnl_cpu_x64.dir\Release\brgemm_matmul_copy_utils.obj") 2>&1 | Select-String -Pattern "__asan" | Measure-Object).Count
$dnImportCount = ([regex]::Matches($dnImports, "__asan_report")).Count
$benchImportCount = ([regex]::Matches($benchImports, "__asan_report")).Count
$hasAsanRuntimeDep = ($dnDeps -match "clang_rt\.asan_dynamic") -and ($dnImports -match "clang_rt\.asan_dynamic") -and ($benchImports -match "clang_rt\.asan_dynamic")
$m2AsanLogs = @(
    (Join-Path $Workspace "docs\project05\evidence\m2\build_asan.log"),
    (Join-Path $Workspace "docs\project05\evidence\m2\build_asan_resume.log")
) | Where-Object { Test-Path $_ }
$lnkWarnings = @()
if ($m2AsanLogs.Count -gt 0) {
    $lnkWarnings = @(Select-String -Path $m2AsanLogs -Pattern "LNK4044|LNK4302" | Select-Object -First 12 | ForEach-Object { $_.Line.Trim() })
}
$report += "== Existing ASan build artifact check =="
$report += $cacheFlags
$report += ("dnnl.dll imports clang_rt: " + [bool]($dnImports -match "clang_rt\.asan_dynamic"))
$report += ("benchdnn.exe imports clang_rt: " + [bool]($benchImports -match "clang_rt\.asan_dynamic"))
$report += ("dnnl.dll __asan_report import references: " + $dnImportCount)
$report += ("benchdnn.exe __asan_report import references: " + $benchImportCount)
$report += ("brgemm_matmul_utils.obj __asan relocation refs: " + $relUtils)
$report += ("brgemm_matmul.obj __asan relocation refs: " + $relMatmul)
$report += ("brgemm_matmul_copy_utils.obj __asan relocation refs: " + $relCopy)
$report += ("LNK warnings in M2 ASan build log: " + ($lnkWarnings -join " || "))
if (-not ($hasAsanRuntimeDep -and $dnImportCount -gt 0 -and $benchImportCount -gt 0 -and $relUtils -gt 0 -and $relMatmul -gt 0)) {
    $failures += "asan_artifact_check"
}

# 2. Minimal C++ negative control built with compile-only /fsanitize=address
$negSrc = Join-Path $Workspace "tools\project05\asan_negative_control"
$negBuild = Join-Path $Workspace "build\tools\asan-negative-control"
if (Test-Path $negBuild) { Remove-Item -Recurse -Force $negBuild }
$cfgOut = & cmake -S $negSrc -B $negBuild -G "Visual Studio 17 2022" -A x64 "-DCMAKE_CXX_FLAGS=/fsanitize=address" 2>&1
$cfgRc = $LASTEXITCODE
$buildOut = & cmake --build $negBuild --config Release 2>&1
$buildRc = $LASTEXITCODE
($cfgOut | ForEach-Object { [string]$_ }) | Set-Content -Path (Join-Path $OutDir "negative_control_configure.log") -Encoding UTF8
($buildOut | ForEach-Object { [string]$_ }) | Set-Content -Path (Join-Path $OutDir "negative_control_build.log") -Encoding UTF8
$negWarnings = @(@($cfgOut) + @($buildOut) | Select-String -Pattern "LNK4044|LNK4302" | ForEach-Object { [string]$_ })
$negExe = Join-Path $negBuild "Release\asan_negative_control.exe"
if (-not (Test-Path $negExe)) {
    $failures += "negative_control_build"
    $report += "negative control build failed"
} else {
    Copy-Item $asanRtDll (Join-Path (Split-Path -Parent $negExe) "clang_rt.asan_dynamic-x86_64.dll") -Force
    $clean = Invoke-Capture $negExe @("clean")
    $err = Invoke-Capture $negExe @()
    $clean | ConvertTo-Json -Depth 3 | Set-Content -Path (Join-Path $OutDir "negative_control_clean.json") -Encoding UTF8
    $err | ConvertTo-Json -Depth 3 | Set-Content -Path (Join-Path $OutDir "negative_control_error.json") -Encoding UTF8
    $cleanOk = ($clean.Rc -eq 0) -and ($clean.Text -match "ASAN_CONTROL clean_ok") -and (-not ($clean.Text -match "AddressSanitizer"))
    $errorOk = ($err.Rc -ne 0) -and ($err.Text -match "AddressSanitizer") -and ($err.Text -match "heap-buffer-overflow")
    $report += "== Negative control =="
    $report += ("configure/rc: " + $cfgRc + " build/rc: " + $buildRc + " linker warnings: " + ($negWarnings -join " || "))
    $report += ("clean rc=" + $clean.Rc + " ok=" + $cleanOk)
    $report += ("error rc=" + $err.Rc + " detected=" + $errorOk)
    $report += ("error report excerpt: " + (($err.Text -split "`n" | Select-Object -First 6) -join " | "))
    if (-not ($cleanOk -and $errorOk)) { $failures += "negative_control_run" }
}

# 3. ASan-instrumented probe against ASan oneDNN build
$probeSrc = Join-Path $Workspace "tools\project05\m2_probe"
$asanProbeBuild = Join-Path $Workspace "build\tools\m2-probe-asan"
if (Test-Path $asanProbeBuild) { Remove-Item -Recurse -Force $asanProbeBuild }
$pcfg = & cmake -S $probeSrc -B $asanProbeBuild -G "Visual Studio 17 2022" -A x64 `
    ("-DONEDNN_ROOT=" + ($Workspace -replace "\\", "/")) `
    ("-DONEDNN_BUILD_DIR=" + ($AsanBuildDir -replace "\\", "/")) `
    "-DCMAKE_CXX_FLAGS=/fsanitize=address" 2>&1
$prc = $LASTEXITCODE
$pbld = & cmake --build $asanProbeBuild --config Release 2>&1
$pbldrc = $LASTEXITCODE
($pcfg | ForEach-Object { [string]$_ }) | Set-Content -Path (Join-Path $OutDir "asan_probe_configure.log") -Encoding UTF8
($pbld | ForEach-Object { [string]$_ }) | Set-Content -Path (Join-Path $OutDir "asan_probe_build.log") -Encoding UTF8
$asanProbeExe = Join-Path $asanProbeBuild "Release\m2_probe.exe"
$probeLog = @()
if (-not (Test-Path $asanProbeExe)) {
    $failures += "asan_probe_build"
    $report += "ASan probe build failed"
} else {
    $probeOutDir = Split-Path -Parent $asanProbeExe
    Copy-Item (Join-Path $AsanBuildDir "src\Release\dnnl.dll") (Join-Path $probeOutDir "dnnl.dll") -Force
    Copy-Item $asanRtDll (Join-Path $probeOutDir "clang_rt.asan_dynamic-x86_64.dll") -Force
    $oldOmp = $env:OMP_NUM_THREADS
    $probeCases = @(
        @{ Label = "ref_mode0"; Args = @("reference", "32", "2048", "2312", "0"); Omp = "8" },
        @{ Label = "ref_mode11"; Args = @("reference", "32", "2048", "2312", "11"); Omp = "8" },
        @{ Label = "ref_fallback_mode0"; Args = @("reference", "2", "2048", "2304", "0"); Omp = "8" },
        @{ Label = "guard_B_end"; Args = @("guard", "32", "2049", "2312", "B", "end", "0"); Omp = "8" },
        @{ Label = "guard_B_end_fallback"; Args = @("guard", "2", "2048", "2304", "B", "end", "0"); Omp = "8" },
        @{ Label = "userscratch_end"; Args = @("userscratch", "255", "2049", "2312", "end"); Omp = "8" },
        @{ Label = "conc_independent"; Args = @("concurrent", "32", "2048", "2304", "independent", "2", "1"); Omp = "1" },
        @{ Label = "conc_shared_user"; Args = @("concurrent", "32", "2048", "2304", "shared_user", "2", "1"); Omp = "1" }
    )
    foreach ($pc in $probeCases) {
        $env:OMP_NUM_THREADS = $pc.Omp
        $r = Invoke-Capture $asanProbeExe $pc.Args
        $hasPass = $r.Text -match "status=PASS"
        $hasError = $r.Text -match "AddressSanitizer|ERROR:"
        $ok = ($r.Rc -eq 0) -and $hasPass -and (-not $hasError)
        if (-not $ok) { $failures += ("asan_probe_" + $pc.Label) }
        $probeLog += ("### " + $pc.Label + " omp=" + $pc.Omp + " rc=" + $r.Rc + " ok=" + $ok)
        $probeLog += ($r.Text -split "`n")
        $report += ("ASan probe " + $pc.Label + " rc=" + $r.Rc + " pass=" + $hasPass + " asan_error=" + $hasError)
    }
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
}
$probeLog | Set-Content -Path (Join-Path $OutDir "asan_probe_runs.log") -Encoding UTF8

# 4. ASan benchdnn sample (enabled copy path + fallback path)
$asanBench = Join-Path $AsanBuildDir "tests\benchdnn\Release\benchdnn.exe"
$benchOk = $true
foreach ($shape in "32x2048:2048x2304", "2x2048:2048x2304") {
    $bench = Invoke-Capture $asanBench @("--matmul", "--mode=C", "--dt=f32", "--stag=ab", "--wtag=ab", "--dtag=ab", $shape)
    $ok = ($bench.Rc -eq 0) -and ($bench.Text -match "tests:1 passed:1") -and (-not ($bench.Text -match "AddressSanitizer"))
    if (-not $ok) { $benchOk = $false; $failures += ("asan_benchdnn_sample_" + $shape) }
    $bench.Text | Set-Content -Path (Join-Path $OutDir ("asan_benchdnn_sample_" + ($shape -replace "[:x]", "_") + ".log")) -Encoding UTF8
    $report += ("ASan benchdnn sample " + $shape + " rc=" + $bench.Rc + " ok=" + $ok)
}
if (-not $benchOk) { $failures += "asan_benchdnn_sample" }

$report += "== Scope notes =="
$report += "C++ objects in oneDNN ASan build and probe are instrumented; negative control proves runtime detects heap-buffer-overflow and exits nonzero."
$report += "JIT-generated x86-64 machine code is not instrumented by ASan; guard-page/canary probes cover JIT memory edges."
$report += "External dependencies (VCOMP140, VCRUNTIME, Windows DLLs) are not ASan-instrumented."
$report += "LNK4044: link.exe ignores /fsanitize=address; MSVC cl objects embed defaultlib clang_rt.asan_dynamic-x86_64, verified by imports and relocations. Correct recipe: pass /fsanitize=address to CMAKE_CXX_FLAGS (compiler) only."
$report += ("failures: " + $(if ($failures.Count -gt 0) { $failures -join "," } else { "none" }))
$report | Set-Content -Path (Join-Path $OutDir "summary_asan.txt") -Encoding UTF8
$report | ForEach-Object { Write-Output $_ }
if ($failures.Count -gt 0) { exit 1 }
exit 0
