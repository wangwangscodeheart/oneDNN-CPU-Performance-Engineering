param(
    [string]$Probe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe\Release\m2_probe.exe",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m3\memory"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$failures = @()
$log = @()
$csv = @("section,label,shape,target,edge,pad,threads,mask,hit,status,canary_ok,inputs_unchanged,pad_modified,detail")

function Set-RunEnv([int]$threads, [int64]$mask, [bool]$verbose) {
    if ($threads -gt 0) { $env:OMP_NUM_THREADS = [string]$threads }
    else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    if ($verbose) { $env:ONEDNN_VERBOSE = "dispatch" }
    else { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue }
    if ($mask -gt 0) { $script:proc.ProcessorAffinity = [IntPtr]$mask }
}
function Invoke-Exe([string]$exe, [string[]]$runArgs) {
    $out = & $exe @runArgs 2>&1
    $rc = $LASTEXITCODE
    $lines = @($out | ForEach-Object { [string]$_ })
    return [pscustomobject]@{ Rc = $rc; Lines = $lines; Text = ($lines -join "`n") }
}
function Add-Log([string]$label, $res) {
    $script:log += ("### " + $label + " rc=" + $res.Rc)
    $script:log += $res.Lines
}
function Get-Field([string]$line, [string]$name) {
    if ($line -and $line -match ("(?:^|\s)" + [regex]::Escape($name) + "=([^\s]+)")) {
        return $Matches[1]
    }
    return ""
}

function Run-GuardCase([string]$label, [int64]$M, [int64]$K, [int64]$N,
        [string]$target, [string]$edge, [int64]$pad, [int]$threads, [int64]$mask,
        [bool]$ExpectHit = $true) {
    Set-RunEnv $threads $mask $true
    $r = Invoke-Exe $Probe @("guard", "$M", "$K", "$N", $target, $edge, "$pad")
    $hit = [bool]($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
    $line = @($r.Lines | Where-Object { $_ -match "^M2GUARD" }) | Select-Object -Last 1
    $status = Get-Field $line "status"
    $canary = Get-Field $line "canary_ok"
    $inputs = Get-Field $line "inputs_unchanged"
    $padmod = Get-Field $line "pad_modified"
    $ok = ($r.Rc -eq 0) -and ($status -eq "PASS") -and ($hit -eq $ExpectHit) -and
        ($canary -eq "1") -and ($inputs -eq "1")
    if (-not $ok) { $script:failures += $label }
    Add-Log $label $r
    $script:csv += ("guard,{0},{1}x{2}:{2}x{3},{4},{5},{6},{7},{8},{9},{10},{11},{12},{13},{14}" -f `
        $label, $M, $K, $N, $target, $edge, $pad, $threads, $mask, $hit, $status,
        $canary, $inputs, $padmod, ($line -replace ",", ";"))
    Write-Output ("guard {0} ({1}/{2}/pad{3}) t={4} hit={5} status={6} canary={7} inputs={8} pad_mod={9}" -f `
        $label, $target, $edge, $pad, $threads, $hit, $status, $canary, $inputs, $padmod)
    return $ok
}

function Run-OtherCase([string]$section, [string]$label, [string[]]$probeArgs,
        [int]$threads, [int64]$mask, [string]$prefix) {
    Set-RunEnv $threads $mask $true
    $r = Invoke-Exe $Probe $probeArgs
    $hit = [bool]($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
    $line = @($r.Lines | Where-Object { $_ -match ("^" + $prefix) }) | Select-Object -Last 1
    $status = Get-Field $line "status"
    $canary = Get-Field $line "canary_ok"
    $inputs = Get-Field $line "inputs_unchanged"
    $ok = ($r.Rc -eq 0) -and ($status -eq "PASS") -and $hit -and ($inputs -eq "1")
    if ($prefix -eq "M3SCRATCH") { $ok = $ok -and ($canary -eq "1") }
    if (-not $ok) { $script:failures += $label }
    Add-Log $label $r
    $script:csv += ("{0},{1},{2},,,,{3},{4},{5},{6},{7},{8},{9},{10}" -f `
        $section, $label, ($probeArgs[1..3] -join "x"), $threads, $mask, $hit,
        $status, $canary, $inputs, "", ($line -replace ",", ";"))
    Write-Output ("{0} {1} t={2} hit={3} status={4} canary={5} inputs={6}" -f `
        $section, $label, $threads, $hit, $status, $canary, $inputs)
    return $ok
}

try {
    # ------------------------------------------------------------------
    # A. Guard-page matrix: A/B/C x end/start x tails/M_chunks/threads
    # ------------------------------------------------------------------
    $guardShapes = @(
        @{ Label = "base"; M = 32; K = 2048; N = 2304; T = 8; Mask = 0x5555 },
        @{ Label = "n_tail"; M = 32; K = 2048; N = 2312; T = 8; Mask = 0x5555 },
        @{ Label = "nk_tail"; M = 32; K = 2049; N = 2312; T = 8; Mask = 0x5555 },
        @{ Label = "k_tail"; M = 32; K = 2056; N = 2304; T = 8; Mask = 0x5555 },
        @{ Label = "mchunk8_p8"; M = 255; K = 2049; N = 2312; T = 8; Mask = 0x5555 },
        @{ Label = "mchunk8_1t"; M = 255; K = 2049; N = 2312; T = 1; Mask = 0x1 },
        @{ Label = "mchunk7_all24"; M = 255; K = 2049; N = 2312; T = 24; Mask = 0xFFFFFF },
        @{ Label = "mchunk8_big"; M = 256; K = 4096; N = 4104; T = 8; Mask = 0x5555 },
        @{ Label = "mchunk7_all24"; M = 256; K = 4096; N = 4104; T = 24; Mask = 0xFFFFFF }
    )
    foreach ($s in $guardShapes) {
        foreach ($target in "A", "B", "C") {
            foreach ($edge in "end", "start") {
                [void](Run-GuardCase ("{0}_{1}_{2}" -f $s.Label, $target, $edge) `
                    $s.M $s.K $s.N $target $edge 0 $s.T $s.Mask)
            }
        }
    }
    # Candidate B cost-gate fallback cases: boundary checks still active, copy
    # path is intentionally not selected (hit=false).
    [void](Run-GuardCase "fallback_small_m_B_end" 2 2048 2304 "B" "end" 0 8 0x5555 $false)
    [void](Run-GuardCase "fallback_small_m_B_start" 2 2048 2304 "B" "start" 0 8 0x5555 $false)
    [void](Run-GuardCase "fallback_nk_tail_B_end" 2 2049 2312 "B" "end" 0 8 0x5555 $false)

    # Padded-stride guard cases (guard uses md.size() contract, includes padding)
    $padCases = @(
        @{ Label = "padB_nk_tail"; M = 32; K = 2049; N = 2312; Target = "B"; Pad = 24; T = 8; Mask = 0x5555 },
        @{ Label = "padA_n_tail"; M = 32; K = 2048; N = 2312; Target = "A"; Pad = 16; T = 8; Mask = 0x5555 },
        @{ Label = "padC_n_tail"; M = 32; K = 2048; N = 2312; Target = "C"; Pad = 24; T = 8; Mask = 0x5555 },
        @{ Label = "padB_mchunk"; M = 255; K = 2049; N = 2312; Target = "B"; Pad = 8; T = 8; Mask = 0x5555 },
        @{ Label = "padA_base"; M = 32; K = 2048; N = 2304; Target = "A"; Pad = 32; T = 8; Mask = 0x5555 },
        @{ Label = "padC_base"; M = 32; K = 2048; N = 2304; Target = "C"; Pad = 32; T = 8; Mask = 0x5555 }
    )
    foreach ($p in $padCases) {
        foreach ($edge in "end", "start") {
            [void](Run-GuardCase ("{0}_{1}" -f $p.Label, $edge) $p.M $p.K $p.N `
                $p.Target $edge $p.Pad $p.T $p.Mask)
        }
    }

    # ------------------------------------------------------------------
    # B. Unaligned-but-valid pointers
    # ------------------------------------------------------------------
    foreach ($off in 1, 3) {
        [void](Run-OtherCase "unaligned" ("base_off{0}" -f $off) `
            @("unaligned", "32", "2048", "2304", "$off") 8 0x5555 "M3UNALIGNED")
    }
    [void](Run-OtherCase "unaligned" "nk_tail_off1" `
        @("unaligned", "32", "2049", "2312", "1") 8 0x5555 "M3UNALIGNED")

    # ------------------------------------------------------------------
    # C. User-managed scratchpad guarded total allocation on both edges
    # ------------------------------------------------------------------
    $scratchCases = @(
        @{ Label = "base"; M = 32; K = 2048; N = 2304; T = 8; Mask = 0x5555 },
        @{ Label = "nk_tail"; M = 32; K = 2049; N = 2312; T = 8; Mask = 0x5555 },
        @{ Label = "mchunk8_p8"; M = 255; K = 2049; N = 2312; T = 8; Mask = 0x5555 },
        @{ Label = "mchunk8_big"; M = 256; K = 4096; N = 4104; T = 8; Mask = 0x5555 },
        @{ Label = "mchunk7_all24"; M = 256; K = 4096; N = 4104; T = 24; Mask = 0xFFFFFF }
    )
    foreach ($s in $scratchCases) {
        foreach ($edge in "end", "start") {
            [void](Run-OtherCase "userscratch" ("{0}_{1}" -f $s.Label, $edge) `
                @("userscratch", "$($s.M)", "$($s.K)", "$($s.N)", $edge) $s.T $s.Mask "M3SCRATCH")
        }
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}

$log | Set-Content -Path (Join-Path $OutDir "memory_safety.log") -Encoding UTF8
$csv | Set-Content -Path (Join-Path $OutDir "memory_safety.csv") -Encoding UTF8
$summary = @(
    ("rows: " + ($csv.Count - 1)),
    ("failures: " + $(if ($failures.Count -gt 0) { $failures -join "," } else { "none" }))
)
$summary | Set-Content -Path (Join-Path $OutDir "summary_memory_safety.txt") -Encoding UTF8
$summary | ForEach-Object { Write-Output $_ }
if ($failures.Count -gt 0) { exit 1 }
exit 0
