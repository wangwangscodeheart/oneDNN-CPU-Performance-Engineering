param(
    [string]$Probe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe\Release\m2_probe.exe",
    [string]$BaselineProbe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe-baseline\m2_probe.exe",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m2",
    [string]$TagPrefix = "m2_probe",
    [int]$Threads = 8,
    [int64]$Mask = 0x5555
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$failures = @()
$lines = @()
function Run-Probe {
    param([string]$Exe, [string[]]$ProbeArgs, [string]$Label, [bool]$Verbose = $false)
    $outFile = Join-Path $OutDir ("probe_" + $TagPrefix + "_" + $Label + ".log")
    if ($Verbose) { $env:ONEDNN_VERBOSE = "dispatch" } else { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue }
    $out = & $Exe @ProbeArgs 2>&1
    $rc = $LASTEXITCODE
    $out | Set-Content -Path $outFile -Encoding UTF8
    foreach ($l in $out) {
        if ([string]$l -match "^M2REF|^M2GUARD|^M2STRIDE|^M2OFFSET|avx2_f32_plain_b_copy:enabled") {
            $script:lines += ("[{0}] {1}" -f $Label, $l)
        }
    }
    if ($rc -ne 0) { $script:failures += ("{0}(rc={1})" -f $Label, $rc) }
    return $rc
}
try {
    $env:OMP_NUM_THREADS = [string]$Threads
    $proc.ProcessorAffinity = [IntPtr]$Mask

    # Target loads: independent FP64 reference, repeat, weight change, input unchanged
    $targets = @(
        @(32, 4096, 3072), @(32, 4096, 4104), @(32, 4096, 4112),
        @(32, 4096, 4160), @(32, 4096, 6144), @(64, 4096, 4104),
        @(128, 4096, 4104), @(256, 4096, 4104)
    )
    foreach ($t in $targets) {
        [void](Run-Probe -Exe $Probe -ProbeArgs @("reference", "$($t[0])", "$($t[1])", "$($t[2])", "0") -Label ("ref_target_{0}x{1}x{2}" -f $t[0], $t[1], $t[2]))
    }
    # Boundary/fallback shapes with independent reference
    $bounds = @(
        @(1, 2048, 4104), @(2, 2048, 4104), @(255, 2048, 4104),
        @(256, 2048, 4104), @(257, 2048, 4104),
        @(32, 2048, 2296), @(32, 2048, 2303), @(32, 2048, 2304),
        @(32, 2048, 2305), @(32, 2048, 2312),
        @(32, 2047, 2304), @(32, 2049, 2304),
        @(128, 2048, 2304), @(2, 2049, 2312), @(2, 2047, 2305)
    )
    foreach ($t in $bounds) {
        [void](Run-Probe -Exe $Probe -ProbeArgs @("reference", "$($t[0])", "$($t[1])", "$($t[2])", "0") -Label ("ref_bound_{0}x{1}x{2}" -f $t[0], $t[1], $t[2]))
    }
    # Value variants: zeros, small, large on representative hit shapes
    foreach ($m in 1, 2, 3) {
        foreach ($t in @(@(32, 2048, 2304), @(2, 2048, 2312), @(2, 2049, 2304))) {
            [void](Run-Probe -Exe $Probe -ProbeArgs @("reference", "$($t[0])", "$($t[1])", "$($t[2])", "$m") -Label ("ref_mode{0}_{1}x{2}x{3}" -f $m, $t[0], $t[1], $t[2]))
        }
    }
    # Guard-page tests (exact end-of-B guard page; separate process per shape)
    $guards = @(@(2, 2048, 2304), @(2, 2048, 2312), @(2, 2049, 2304),
                @(2, 2049, 2312), @(32, 2048, 4104), @(32, 4096, 4104))
    foreach ($t in $guards) {
        [void](Run-Probe -Exe $Probe -ProbeArgs @("guard", "$($t[0])", "$($t[1])", "$($t[2])") -Label ("guard_{0}x{1}x{2}" -f $t[0], $t[1], $t[2]))
    }
    # Padded plain strides (A/B/C row padding), verify new-policy hit via verbose
    foreach ($t in @(@(2, 2048, 2304, 32), @(32, 2048, 4104, 64), @(2, 2049, 2312, 16))) {
        [void](Run-Probe -Exe $Probe -ProbeArgs @("strided", "$($t[0])", "$($t[1])", "$($t[2])", "$($t[3])") -Label ("strided_{0}x{1}x{2}_pad{3}" -f $t[0], $t[1], $t[2], $t[3]) -Verbose $true)
    }
    # Non-zero submemory offset: document pre-existing upstream behavior and no new-policy hit.
    Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue
    [void](Run-Probe -Exe $Probe -ProbeArgs @("offset", "2", "2048", "2304") -Label "offset_candidate")
    [void](Run-Probe -Exe $BaselineProbe -ProbeArgs @("offset", "2", "2048", "2304") -Label "offset_baseline")
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}
$summary = Join-Path $OutDir ("summary_" + $TagPrefix + ".txt")
$lines | Set-Content -Path $summary -Encoding UTF8
Write-Output ("probe failures: " + ($(if ($failures.Count) { $failures -join "," } else { "none" })))
Write-Output ("summary: " + $summary)
# offset is a documented pre-existing limitation (baseline and candidate both fail); not a new-policy failure
$realFails = @($failures | Where-Object { $_ -notmatch "offset_" })
if ($realFails.Count -gt 0) { exit 1 }
exit 0
