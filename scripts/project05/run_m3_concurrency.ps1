param(
    [string]$Probe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe\Release\m2_probe.exe",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m3\concurrency"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$failures = @()
$log = @()
$csv = @("label,scenario,threads,mask,workers,cycles,hit_lines,worker_pass,worker_fail,summary_status,rc,detail")

function Set-RunEnv([int]$threads, [int64]$mask, [bool]$verbose) {
    if ($threads -gt 0) { $env:OMP_NUM_THREADS = [string]$threads }
    else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    if ($verbose) { $env:ONEDNN_VERBOSE = "dispatch" }
    else { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue }
    if ($mask -gt 0) { $script:proc.ProcessorAffinity = [IntPtr]$mask }
}

$cases = @(
    @{ Label = "indep_omp1_w4c3"; Scenario = "independent"; T = 1; Mask = 0x5555; W = 4; C = 3; M = 32; K = 2048; N = 2304; ExpectHit = $true },
    @{ Label = "indep_omp8_w2c2"; Scenario = "independent"; T = 8; Mask = 0x5555; W = 2; C = 2; M = 32; K = 2048; N = 2304; ExpectHit = $true },
    @{ Label = "shared_user_omp1_w4c3"; Scenario = "shared_user"; T = 1; Mask = 0x5555; W = 4; C = 3; M = 32; K = 2048; N = 2304; ExpectHit = $true },
    @{ Label = "shared_user_omp2_w4c2"; Scenario = "shared_user"; T = 2; Mask = 0x5555; W = 4; C = 2; M = 32; K = 2048; N = 2304; ExpectHit = $true },
    @{ Label = "shared_user_omp8_w2c2_all24"; Scenario = "shared_user"; T = 8; Mask = 0xFFFFFF; W = 2; C = 2; M = 32; K = 2048; N = 2304; ExpectHit = $true },
    @{ Label = "shared_user_omp24_w2c2"; Scenario = "shared_user"; T = 24; Mask = 0xFFFFFF; W = 2; C = 2; M = 32; K = 2048; N = 2304; ExpectHit = $true },
    @{ Label = "indep_omp8_fallback_small_m"; Scenario = "independent"; T = 8; Mask = 0x5555; W = 2; C = 2; M = 2; K = 2048; N = 2304; ExpectHit = $false }
)

try {
    foreach ($c in $cases) {
        Set-RunEnv $c.T $c.Mask $true
        $out = & $Probe @("concurrent", "$($c.M)", "$($c.K)", "$($c.N)", $c.Scenario, "$($c.W)", "$($c.C)") 2>&1
        $rc = $LASTEXITCODE
        $lines = @($out | ForEach-Object { [string]$_ })
        $script:log += ("### " + $c.Label + " rc=" + $rc)
        $script:log += $lines
        $workerLines = @($lines | Where-Object { $_ -match "^M3CONC scenario=" })
        $workerPass = @($workerLines | Where-Object { $_ -match "status=PASS" }).Count
        $workerFail = $workerLines.Count - $workerPass
        $summaryLine = @($lines | Where-Object { $_ -match "^M3CONC_SUMMARY" }) | Select-Object -Last 1
        $summaryStatus = ""
        if ($summaryLine -and $summaryLine -match "status=(\S+)") { $summaryStatus = $Matches[1] }
        $hitLines = @($lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled").Count
        $fallbackLines = @($lines | Select-String -Pattern "avx2_f32_plain_b_copy:fallback").Count
        $hitOk = if ($c.ExpectHit) { $hitLines -gt 0 } else { $fallbackLines -gt 0 }
        $canaryFail = @($lines | Where-Object { $_ -match "scratch_canary_ok=0" }).Count
        $ok = ($rc -eq 0) -and ($summaryStatus -eq "PASS") -and ($workerFail -eq 0) -and
            ($workerPass -eq $c.W) -and $hitOk -and ($canaryFail -eq 0)
        if (-not $ok) { $script:failures += $c.Label }
        $detail = if ($summaryLine) { $summaryLine -replace ",", ";" } else { "" }
        $script:csv += ("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11}" -f `
            $c.Label, $c.Scenario, $c.T, $c.Mask, $c.W, $c.C, $hitLines,
            $workerPass, $workerFail, $summaryStatus, $rc, $detail)
        Write-Output ("conc {0} rc={1} workers={2}/{3} hit_lines={4} canary_fail={5} summary={6}" -f `
            $c.Label, $rc, $workerPass, $c.W, $hitLines, $canaryFail, $summaryStatus)
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}

$log | Set-Content -Path (Join-Path $OutDir "concurrency.log") -Encoding UTF8
$csv | Set-Content -Path (Join-Path $OutDir "concurrency.csv") -Encoding UTF8
$summary = @(
    ("cases: " + $cases.Count),
    ("failures: " + $(if ($failures.Count -gt 0) { $failures -join "," } else { "none" }))
)
$summary | Set-Content -Path (Join-Path $OutDir "summary_concurrency.txt") -Encoding UTF8
$summary | ForEach-Object { Write-Output $_ }
if ($failures.Count -gt 0) { exit 1 }
exit 0
