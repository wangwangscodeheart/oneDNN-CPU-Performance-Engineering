param(
    [string]$Workspace = "D:\oneDNN-CPU-Performance-Engineering",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m3\upstream",
    [int]$Threads = 8,
    [int64]$Mask = 0x5555
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$summary = @()
$failures = @()
$csv = @("name,config,rc,status,detail")

function Run-Capture([string]$exe, [string[]]$runArgs, [string]$logName, [string]$workdir = "") {
    if ($workdir) { Push-Location $workdir }
    $out = & $exe @runArgs 2>&1
    $rc = $LASTEXITCODE
    if ($workdir) { Pop-Location }
    $lines = @($out | ForEach-Object { [string]$_ })
    $lines | Set-Content -Path (Join-Path $OutDir $logName) -Encoding UTF8
    return [pscustomobject]@{ Rc = $rc; Lines = $lines; Text = ($lines -join "`n") }
}
function Get-LastMatch($lines, [string]$pattern) {
    $m = @($lines | Where-Object { $_ -match $pattern })
    if ($m.Count -gt 0) { return $m[$m.Count - 1] }
    return ""
}

try {
    $env:OMP_NUM_THREADS = [string]$Threads
    Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue
    if ($Mask -gt 0) { $proc.ProcessorAffinity = [IntPtr]$Mask }

    $tests = @(
        @{ Name = "test_matmul_release"; Exe = "build\win-release\tests\gtests\Release\test_matmul.exe"; Args = @("--gtest_brief=1"); Expect = "47" },
        @{ Name = "test_matmul_debug"; Exe = "build\win-debug\tests\gtests\Debug\test_matmul.exe"; Args = @("--gtest_brief=1"); Expect = "47" },
        @{ Name = "test_gemm_f32_release"; Exe = "build\win-release\tests\gtests\Release\test_gemm_f32.exe"; Args = @("--gtest_brief=1"); Expect = "117" },
        @{ Name = "test_gemm_f32_debug"; Exe = "build\win-debug\tests\gtests\Debug\test_gemm_f32.exe"; Args = @("--gtest_brief=1"); Expect = "117" }
    )
    foreach ($t in $tests) {
        $r = Run-Capture (Join-Path $Workspace $t.Exe) $t.Args ($t.Name + "_m3.log")
        $passedLine = Get-LastMatch $r.Lines "^\[\s+PASSED\s+\]"
        $skippedLine = Get-LastMatch $r.Lines "^\[\s+SKIPPED\s+\]"
        $ok = ($r.Rc -eq 0) -and ($passedLine -match ("PASSED\s+\]\s+" + $t.Expect + "\s+tests"))
        if (-not $ok) { $script:failures += $t.Name }
        $script:summary += ("{0}: rc={1} {2} {3}" -f $t.Name, $r.Rc, $passedLine, $skippedLine)
        $script:csv += ("{0},{1},{2},{3},{4}" -f $t.Name, "release/debug", $r.Rc, $(if ($ok) { "PASS" } else { "FAIL" }), (($passedLine + " " + $skippedLine) -replace ",", ";"))
    }

    foreach ($cfg in "release", "debug") {
        $exe = if ($cfg -eq "release") { Join-Path $Workspace "build\win-release\tests\Release\api-c.exe" } else { Join-Path $Workspace "build\win-debug\tests\Debug\api-c.exe" }
        $r = Run-Capture $exe @() ("api_c_" + $cfg + "_m3.log")
        $ok = ($r.Rc -eq 0)
        if (-not $ok) { $script:failures += ("api_c_" + $cfg) }
        $script:summary += ("api-c {0}: rc={1}" -f $cfg, $r.Rc)
        $script:csv += ("api_c_{0},{0},{1},{2},{3}" -f $cfg, $r.Rc, $(if ($ok) { "PASS" } else { "FAIL" }), (($r.Lines | Select-Object -Last 1) -replace ",", ";"))
    }

    $ctest = "C:\Program Files\CMake\bin\ctest.exe"
    if (Test-Path $ctest) {
        $r = Run-Capture $ctest @("-C", "Release", "-R", "^(api-c|test_matmul)$") "ctest_release_m3.log" (Join-Path $Workspace "build\win-release")
        $ok = ($r.Rc -eq 0) -and ($r.Text -match "100% tests passed")
        if (-not $ok) { $script:failures += "ctest_release" }
        $script:summary += ("ctest release: rc={0} {1}" -f $r.Rc, (Get-LastMatch $r.Lines "tests passed"))
        $script:csv += ("ctest_release,release,{0},{1},{2}" -f $r.Rc, $(if ($ok) { "PASS" } else { "FAIL" }), ((Get-LastMatch $r.Lines "tests passed") -replace ",", ";"))
    }

    # benchdnn smoke (candidate and baseline)
    $benchWork = Join-Path $Workspace "build\win-release\tests\benchdnn"
    $candBench = Join-Path $benchWork "Release\benchdnn.exe"
    $baseBench = Join-Path $Workspace "build\baseline-v3.14.2\benchdnn.exe"
    $smokeArgs = @("--matmul", "--mode=C", "--dt=f32", "--batch=inputs/matmul/test_matmul_smoke")
    $candSmoke = Run-Capture $candBench $smokeArgs "benchdnn_smoke_m3.log" $benchWork
    $baseSmoke = Run-Capture $baseBench $smokeArgs "benchdnn_smoke_baseline_m3.log" $benchWork
    $candStatus = Get-LastMatch $candSmoke.Lines "^tests:\d+"
    $baseStatus = Get-LastMatch $baseSmoke.Lines "^tests:\d+"
    $mistrusted = @($candSmoke.Lines | Where-Object { $_ -match "MISTRUSTED\s+\(" })
    $mistrusted | Set-Content -Path (Join-Path $OutDir "smoke_mistrusted_m3.txt") -Encoding UTF8
    $mistrustedInPolicy = @($mistrusted | Where-Object { $_ -match "brg_matmul:avx2" -or $_ -match "--dt=f32" })
    $smokeOk = ($candSmoke.Rc -eq 0) -and ($candStatus -match "failed:0") -and ($candStatus -eq $baseStatus) -and ($mistrusted.Count -eq 6) -and ($mistrustedInPolicy.Count -eq 0)
    if (-not $smokeOk) { $script:failures += "benchdnn_smoke" }
    $script:summary += ("benchdnn smoke cand: " + $candStatus)
    $script:summary += ("benchdnn smoke base: " + $baseStatus)
    $script:summary += ("smoke mistrusted cases: " + $mistrusted.Count + " involving_policy=" + $mistrustedInPolicy.Count)
    $script:csv += ("benchdnn_smoke,candidate,{0},{1},{2}" -f $candSmoke.Rc, $(if ($smokeOk) { "PASS" } else { "FAIL" }), ($candStatus -replace ",", ";"))

    # benchdnn shapes_2d
    $shapes2d = Run-Capture $candBench @("--matmul", "--mode=C", "--dt=f32", "--batch=inputs/matmul/shapes_2d") "benchdnn_shapes_2d_m3.log" $benchWork
    $s2dStatus = Get-LastMatch $shapes2d.Lines "^tests:\d+"
    $s2dOk = ($shapes2d.Rc -eq 0) -and ($s2dStatus -match "failed:0")
    if (-not $s2dOk) { $script:failures += "shapes_2d" }
    $script:summary += ("benchdnn shapes_2d: " + $s2dStatus)
    $script:csv += ("benchdnn_shapes_2d,candidate,{0},{1},{2}" -f $shapes2d.Rc, $(if ($s2dOk) { "PASS" } else { "FAIL" }), ($s2dStatus -replace ",", ";"))

    # benchdnn bitwise determinism sample
    $bwArgs = @("--matmul", "--mode=B", "--dt=f32", "--impl=brg_matmul:avx2", "--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-deterministic=false", "7x13:13x9", "128x128:128x128", "1023x1025:1025x769", "32x4096:4096x4104")
    $bitwise = Run-Capture $candBench $bwArgs "benchdnn_bitwise_m3.log" $benchWork
    $bwStatus = Get-LastMatch $bitwise.Lines "^tests:\d+"
    $bwOk = ($bitwise.Rc -eq 0) -and ($bwStatus -match "passed:4") -and ($bwStatus -match "failed:0")
    if (-not $bwOk) { $script:failures += "bitwise" }
    $script:summary += ("benchdnn bitwise: " + $bwStatus)
    $script:csv += ("benchdnn_bitwise,candidate,{0},{1},{2}" -f $bitwise.Rc, $(if ($bwOk) { "PASS" } else { "FAIL" }), ($bwStatus -replace ",", ";"))

    # Debug benchdnn sample (hit + tails)
    $debugWork = Join-Path $Workspace "build\win-debug\tests\benchdnn"
    $debugBench = Join-Path $debugWork "Debug\benchdnn.exe"
    $debugOut = @()
    $debugOk = $true
    $debugShapes = @(
        @{ Shape = "32x2048:2048x2304"; Hit = $true },
        @{ Shape = "32x2049:2049x2312"; Hit = $true },
        @{ Shape = "2x2048:2048x2304"; Hit = $false }
    )
    foreach ($s in $debugShapes) {
        $shape = $s.Shape
        $env:ONEDNN_VERBOSE = "dispatch"
        $dr = Run-Capture $debugBench @("--matmul", "--mode=C", "--dt=f32", "--impl=brg_matmul:avx2", "--stag=ab", "--wtag=ab", "--dtag=ab", $shape) ("benchdnn_debug_" + ($shape -replace "[:x]", "_") + "_m3.log") $debugWork
        Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue
        $ds = Get-LastMatch $dr.Lines "^tests:\d+"
        $dh = [bool]($dr.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
        if (-not (($dr.Rc -eq 0) -and ($ds -match "passed:1") -and ($ds -match "failed:0") -and ($dh -eq $s.Hit))) { $debugOk = $false }
        $debugOut += ($shape + " " + $ds + " hit=" + $dh + "/" + $s.Hit)
    }
    if (-not $debugOk) { $script:failures += "debug_benchdnn" }
    $script:summary += ("Debug benchdnn: " + ($debugOut -join " | "))
    $script:csv += ("benchdnn_debug,candidate,{0},{1},{2}" -f 0, $(if ($debugOk) { "PASS" } else { "FAIL" }), (($debugOut -join " ; ") -replace ",", ";"))
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}

$summary += ("failures: " + $(if ($failures.Count -gt 0) { $failures -join "," } else { "none" }))
$summary | Set-Content -Path (Join-Path $OutDir "summary_upstream_m3.txt") -Encoding UTF8
$csv | Set-Content -Path (Join-Path $OutDir "upstream_m3.csv") -Encoding UTF8
$summary | ForEach-Object { Write-Output $_ }
if ($failures.Count -gt 0) { exit 1 }
exit 0
