param(
    [string]$Probe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe\Release\m2_probe.exe",
    [string]$BaselineProbe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe-baseline\m2_probe.exe",
    [string]$CandidateBench = "D:\oneDNN-CPU-Performance-Engineering\build\win-release\tests\benchdnn\Release\benchdnn.exe",
    [string]$BaselineBench = "D:\oneDNN-CPU-Performance-Engineering\build\baseline-v3.14.2\benchdnn.exe",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m3\correctness"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$failures = @()
$probeLog = @()
$probeCsv = @("section,label,shape,threads,mask,expected_hit,actual_hit,status,rc,detail")
$modeCsv = @("shape,mode,status,max_abs_err,max_rel_err,max_tol_ratio,inputs_unchanged,tol_floor,nonfinite_checked,mxcsr")
$benchCsv = @("name,shape,cand_hit,expect_hit,cand_status,base_status,cand_impl,base_impl,ok,note")
$configCsv = @("config,threads,mask,shape,hit,M_blk,N_blk,K_blk,M_chunks,N_chunks,K_chunks,LDB,wei_n_blk,use_buffer_b,scratchpad_bytes")
$threadCsv = @("label,created_with_threads,scratchpad_bytes,threads,active_threads,threads_used,status,rc")

function Is-Pow2([int64]$v) {
    return ($v -gt 0) -and (($v -band ($v - 1)) -eq 0)
}
function Expected-PolicyHit([int64]$M, [int64]$K, [int64]$N, [int]$Threads = 8) {
    $domain = (($M -gt 1) -and ($M -le 256) -and ($N -ge 2304) -and
        ($K -ge 2048) -and (($N % 8) -eq 0) -and (-not (Is-Pow2 $N)))
    if (-not $domain) { return $false }
    # Candidate B cost gate: host L3 = per-core L3 share * logical CPUs
    # (1310720 * 24 from platform probe); physical core count = 12.
    $l3Bytes = 31457280.0
    $spanBytes = [double]$K * $N * 4.0
    if ($spanBytes -gt $l3Bytes) { return $true }
    $nChunks = [math]::Ceiling($N / 64.0)
    $mBlk = [math]::Min([int64]$M, [int64]32)
    $mChunks = [math]::Ceiling($M / [double]$mBlk)
    $copyBytes = $mChunks * $nChunks * $K * 64.0 * 4.0
    $q = (2.0 * $M * $N * $K) / $copyBytes
    $threshold = if ($Threads -gt 12) { 16.0 } else { 8.0 }
    return ($q -ge $threshold)
}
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
function Add-ProbeLog([string]$label, $res) {
    $script:probeLog += ("### " + $label + " rc=" + $res.Rc)
    $script:probeLog += $res.Lines
}
function Get-LastStatusLine($res) {
    $m = @($res.Lines | Where-Object { $_ -match "tests:\d+ passed:\d+" })
    if ($m.Count -gt 0) { return $m[$m.Count - 1] }
    return ""
}
function Get-ImplSummary($res) {
    $m = @($res.Lines | Where-Object { $_ -match "\(\s*\d+%\)" -and $_ -match "\|" })
    if ($m.Count -gt 0) { return $m[$m.Count - 1].Trim() }
    return ""
}

try {
    # ------------------------------------------------------------------
    # A. Predicate / block boundary independent FP64 reference probes
    # ------------------------------------------------------------------
    $refCases = @()
    foreach ($M in 1, 2, 31, 32, 33, 255, 256, 257) {
        $refCases += @{ Label = ("m_$M"); M = $M; K = 2048; N = 4104; Mode = 0 }
    }
    foreach ($N in 2296, 2303, 2304, 2305, 2312, 2360, 2368, 2048, 4096) {
        $refCases += @{ Label = ("n_$N"); M = 32; K = 2048; N = $N; Mode = 0 }
    }
    $refCases += @{ Label = "n_pow2_8192"; M = 2; K = 2048; N = 8192; Mode = 0 }
    foreach ($K in 2047, 2048, 2049, 3071, 3072, 3073) {
        $refCases += @{ Label = ("k_$K"); M = 32; K = $K; N = 2304; Mode = 0 }
    }
    $refCases += @{ Label = "k_tail_2056"; M = 2; K = 2056; N = 2304; Mode = 0 }
    $refCases += @{ Label = "k_tail_2057"; M = 32; K = 2057; N = 2312; Mode = 0 }
    $refCases += @{ Label = "tail_both"; M = 2; K = 2049; N = 2312; Mode = 0 }
    $refCases += @{ Label = "large_n_pow2_16384"; M = 2; K = 2048; N = 16384; Mode = 0 }
    $refCases += @{ Label = "large_n_12288"; M = 2; K = 2048; N = 12288; Mode = 0 }
    $refCases += @{ Label = "large_k_8192"; M = 2; K = 8192; N = 2304; Mode = 0 }

    foreach ($c in $refCases) {
        $t = 8; $mask = 0x5555
        Set-RunEnv $t $mask $true
        $r = Invoke-Exe $Probe @("reference", "$($c.M)", "$($c.K)", "$($c.N)", "$($c.Mode)")
        $hit = [bool]($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
        $expectHit = Expected-PolicyHit $c.M $c.K $c.N
        $line = @($r.Lines | Where-Object { $_ -match "^M2REF" }) | Select-Object -Last 1
        $status = if ($line) { if ($line -match "status=(\S+)") { $Matches[1] } else { "NO_STATUS" } } else { "NO_LINE" }
        $ok = ($r.Rc -eq 0) -and ($status -eq "PASS") -and ($hit -eq $expectHit)
        if (-not $ok) { $script:failures += ("ref_" + $c.Label) }
        Add-ProbeLog ("ref_" + $c.Label) $r
        $script:probeCsv += ("ref,{0},{1}x{2}:{2}x{3},{4},{5},{6},{7},{8},{9},{10}" -f `
            $c.Label, $c.M, $c.K, $c.N, $t, $mask, $expectHit, $hit, $status, $r.Rc, ($line -replace ",", ";"))
        Write-Output ("ref {0} M={1} K={2} N={3} hit={4}/{5} status={6} rc={7}" -f $c.Label, $c.M, $c.K, $c.N, $hit, $expectHit, $status, $r.Rc)
    }

    # ------------------------------------------------------------------
    # B. Numerical value/boundary modes (4..11) on representative shapes
    # ------------------------------------------------------------------
    $modeShapes = @(
        @{ M = 8; K = 2048; N = 2312 },
        @{ M = 2; K = 2049; N = 2304 },
        @{ M = 32; K = 2048; N = 2304 }
    )
    $modeList = @(4, 5, 6, 7, 8, 9, 10, 11)
    foreach ($s in $modeShapes) {
        foreach ($m in $modeList) {
            Set-RunEnv 8 0x5555 $false
            $r = Invoke-Exe $Probe @("reference", "$($s.M)", "$($s.K)", "$($s.N)", "$m")
            $line = @($r.Lines | Where-Object { $_ -match "^M2REF" }) | Select-Object -Last 1
            $status = if ($line -and $line -match "status=(\S+)") { $Matches[1] } else { "NO_LINE" }
            $ok = ($r.Rc -eq 0) -and ($status -eq "PASS")
            if (-not $ok) { $script:failures += ("mode${m}_{0}x{1}x{2}" -f $s.M, $s.K, $s.N) }
            Add-ProbeLog ("mode{0}_{1}x{2}x{3}" -f $m, $s.M, $s.K, $s.N) $r
            $f = @{ max_abs = ""; max_rel = ""; max_tol = ""; unch = ""; floor = ""; nf = ""; mxcsr = "" }
            if ($line) {
                if ($line -match "max_abs_err=(\S+)") { $f.max_abs = $Matches[1] }
                if ($line -match "max_rel_err=(\S+)") { $f.max_rel = $Matches[1] }
                if ($line -match "max_tol_ratio=(\S+)") { $f.max_tol = $Matches[1] }
                if ($line -match "inputs_unchanged=(\d)") { $f.unch = $Matches[1] }
                if ($line -match "tol_floor=(\S+)") { $f.floor = $Matches[1] }
                if ($line -match "nonfinite_checked=(\d+)") { $f.nf = $Matches[1] }
                if ($line -match "mxcsr=(\S+)") { $f.mxcsr = $Matches[1] }
            }
            $script:modeCsv += ("{0}x{1}x{2},mode{3},{4},{5},{6},{7},{8},{9},{10},{11}" -f `
                $s.M, $s.K, $s.N, $m, $status, $f.max_abs, $f.max_rel, $f.max_tol,
                $f.unch, $f.floor, $f.nf, $f.mxcsr)
            Write-Output ("mode {0} {1}x{2}x{3} status={4} rc={5} tol_ratio={6}" -f $m, $s.M, $s.K, $s.N, $status, $r.Rc, $f.max_tol)
        }
    }

    # Baseline parity for subnormal and non-finite modes
    foreach ($m in 9, 10, 11) {
        Set-RunEnv 8 0x5555 $false
        $rc = Invoke-Exe $BaselineProbe @("reference", "8", "2048", "2312", "$m")
        $line = @($rc.Lines | Where-Object { $_ -match "^M2REF" }) | Select-Object -Last 1
        $status = if ($line -and $line -match "status=(\S+)") { $Matches[1] } else { "NO_LINE" }
        Add-ProbeLog ("baseline_mode${m}_8x2048x2312") $rc
        $script:probeCsv += ("baseline_mode,{0},8x2048:2048x2312,8,21845,,,{1},{2},{3}" -f $m, $status, $rc.Rc, ($line -replace ",", ";"))
        if ($rc.Rc -ne 0 -or $status -ne "PASS") { $script:failures += ("baseline_mode$m") }
        Write-Output ("baseline mode {0} status={1} rc={2}" -f $m, $status, $rc.Rc)
    }

    # Non-zero submemory offset: pre-existing upstream limitation, compare both
    Set-RunEnv 8 0x5555 $true
    $oc = Invoke-Exe $Probe @("offset", "2", "2048", "2304")
    $oh = [bool]($oc.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
    $ob = Invoke-Exe $BaselineProbe @("offset", "2", "2048", "2304")
    Add-ProbeLog "offset_candidate" $oc
    Add-ProbeLog "offset_baseline" $ob
    $ocStatus = @($oc.Lines | Where-Object { $_ -match "^M2OFFSET" })
    $obStatus = @($ob.Lines | Where-Object { $_ -match "^M2OFFSET" })
    $script:probeCsv += ("offset,candidate,2x2048:2048x2304,8,21845,false,{0},DOCUMENTED,{1},{2}" -f $oh, $oc.Rc, (($ocStatus -join " || ") -replace ",", ";"))
    $script:probeCsv += ("offset,baseline,2x2048:2048x2304,8,21845,false,false,DOCUMENTED,{0},{1}" -f $ob.Rc, (($obStatus -join " || ") -replace ",", ";"))
    Write-Output ("offset candidate hit={0} rc={1} lines={2}; baseline rc={3} lines={4}" -f $oh, $oc.Rc, $ocStatus.Count, $ob.Rc, $obStatus.Count)
    if ($oh) { $script:failures += "offset_new_policy_hit" }

    # ------------------------------------------------------------------
    # C. Memory descriptor and attribute boundary via benchdnn
    # ------------------------------------------------------------------
    $benchCases = @(
        @{ Name = "plain_hit"; Shape = "32x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $true; Outcome = "PASS" },
        @{ Name = "fallback_small_m"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "pad_A"; Shape = "32x2048:2048x2304"; Args = @("--strides=2080x1:2304x1:2304x1"); Hit = $true; Outcome = "PASS" },
        @{ Name = "pad_B"; Shape = "32x2048:2048x2304"; Args = @("--strides=2048x1:2336x1:2304x1"); Hit = $true; Outcome = "PASS" },
        @{ Name = "pad_C"; Shape = "32x2048:2048x2304"; Args = @("--strides=2048x1:2304x1:2368x1"); Hit = $true; Outcome = "PASS" },
        @{ Name = "pad_all"; Shape = "32x2048:2048x2304"; Args = @("--strides=2080x1:2336x1:2368x1"); Hit = $true; Outcome = "PASS" },
        @{ Name = "fallback_pad_B"; Shape = "2x2048:2048x2304"; Args = @("--strides=2048x1:2336x1:2304x1"); Hit = $false; Outcome = "PASS" },
        @{ Name = "pad_A_blockedB"; Shape = "2x2048:2048x2304"; Args = @("--strides=2080x1::"); Hit = $false; Outcome = "PASS" },
        @{ Name = "wtag_ba"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ba", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "wtag_any"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=any", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "wtag_blocked"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=BA16a64b", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "stag_ba"; Shape = "2x2048:2048x2304"; Args = @("--stag=ba", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "stag_any_dtag_any"; Shape = "32x2048:2048x2304"; Args = @("--stag=any", "--wtag=ab", "--dtag=any", "--impl=brg_matmul:avx2"); Hit = $true; Outcome = "PASS" },
        @{ Name = "dtag_ba"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ba", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "SKIP" },
        @{ Name = "batch3d"; Shape = "4x16x2048:4x2048x2304"; Args = @("--stag=abx", "--wtag=abx", "--dtag=abx", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "batch1_3d"; Shape = "1x2x2048:1x2048x2304"; Args = @("--stag=abx", "--wtag=abx", "--dtag=abx", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "broadcast_batch"; Shape = "1x2x2048:4x2048x2304"; Args = @("--stag=abx", "--wtag=abx", "--dtag=abx", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "runtime_m"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--runtime_dims_masks=1:0"); Hit = $false; Outcome = "PASS" },
        @{ Name = "runtime_n"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--runtime_dims_masks=0:2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "sparse_csr"; Shape = "2x2048:2048x2304"; Args = @("--dt=f32", "--encoding=:csr+0.99:", "--stag=ab", "--wtag=ab", "--dtag=ab"); Hit = $false; Outcome = "PASS" },
        @{ Name = "sparse_packed"; Shape = "2x2048:2048x2304"; Args = @("--dt=u8:s8:s32", "--encoding=:packed+0.99:", "--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "SKIP" },
        @{ Name = "attr_bias"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--bia-dt=f32", "--bia_mask=2", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_relu"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=relu", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_linear"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=linear:0.5:0.25", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_sum"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=sum:1", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_binary"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=binary_add:f32:2", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_prelu"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=prelu:per_oc", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_scale_src"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-scales=src:common:0.5", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_scale_wei"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-scales=wei:common:0.5", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_scale_wei_per_oc"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-scales=wei:per_oc:f32", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_scale_dst"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-scales=dst:common:0.5", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_scale_all"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-scales=src:common:0.5+wei:common:0.5+dst:common:0.5", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_zp_src"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-zero-points=src:common:3", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "REJECT" },
        @{ Name = "attr_zp_wei"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-zero-points=wei:common:3", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "REJECT" },
        @{ Name = "attr_decompression"; Shape = "2x2048:2048x2304"; Args = @("--dt=f32:s8:f32", "--attr-fpmath=strict:true", "--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "PASS" },
        @{ Name = "attr_fpmath_bf16"; Shape = "32x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-fpmath=bf16", "--impl=brg_matmul:avx2"); Hit = $true; Outcome = "PASS" },
        @{ Name = "attr_acc_relaxed"; Shape = "32x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-acc-mode=relaxed", "--impl=brg_matmul:avx2"); Hit = $true; Outcome = "PASS" },
        @{ Name = "attr_dropout"; Shape = "2x2048:2048x2304"; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-dropout=0.5", "--impl=brg_matmul:avx2"); Hit = $false; Outcome = "SKIP" }
    )
    foreach ($c in $benchCases) {
        $baseArgs = @("--matmul", "--mode=C")
        $hasDt = [bool]($c.Args | Where-Object { $_ -match "^--dt=" })
        if (-not $hasDt) { $baseArgs += "--dt=f32" }
        $baseArgs += $c.Args + @($c.Shape)
        Set-RunEnv 8 0x5555 $true
        $cand = Invoke-Exe $CandidateBench $baseArgs
        $hit = [bool]($cand.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
        $candStatus = Get-LastStatusLine $cand
        $candImpl = Get-ImplSummary $cand
        Set-RunEnv 8 0x5555 $false
        $base = Invoke-Exe $BaselineBench $baseArgs
        $baseStatus = Get-LastStatusLine $base
        $baseImpl = Get-ImplSummary $base
        $statusText = if ($candStatus) { $candStatus } else { "" }
        $baseText = if ($baseStatus) { $baseStatus } else { "" }
        $ok = ($candStatus -eq $baseStatus) -and ($candImpl -eq $baseImpl)
        if ($c.Outcome -eq "PASS") {
            $ok = $ok -and ($cand.Rc -eq 0) -and ($statusText -match "tests:1 passed:1") -and ($statusText -match "failed:0")
        } elseif ($c.Outcome -eq "REJECT") {
            $ok = $ok -and ($cand.Rc -eq $base.Rc) -and (-not ($statusText -match "tests:1 passed:1"))
        } elseif ($c.Outcome -eq "SKIP") {
            $ok = $ok -and ($cand.Rc -eq $base.Rc) -and ($statusText -match "skipped:1")
        }
        if ($hit -ne $c.Hit) { $ok = $false }
        if (-not $ok) { $script:failures += ("bench_" + $c.Name) }
        Add-ProbeLog ("bench_cand_" + $c.Name) $cand
        Add-ProbeLog ("bench_base_" + $c.Name) $base
        $script:benchCsv += ("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9}" -f `
            $c.Name, $c.Shape, $hit, $c.Hit, ($statusText -replace ",", ";"),
            ($baseText -replace ",", ";"), ($candImpl -replace ",", ";"),
            ($baseImpl -replace ",", ";"), $ok, $c.Outcome)
        Write-Output ("bench {0} hit={1}/{2} ok={3} cand='{4}' base='{5}'" -f $c.Name, $hit, $c.Hit, $ok, $statusText, $baseText)
    }

    # ------------------------------------------------------------------
    # D. Configuration contract matrix across thread configurations
    # ------------------------------------------------------------------
    $threadConfigs = @(
        @{ Name = "1t"; T = 1; Mask = 0x1 },
        @{ Name = "T2"; T = 2; Mask = 0x5 },
        @{ Name = "T4"; T = 4; Mask = 0x55 },
        @{ Name = "P8"; T = 8; Mask = 0x5555 },
        @{ Name = "ALL24"; T = 24; Mask = 0xFFFFFF }
    )
    $configShapes = @(
        @{ M = 32; K = 2048; N = 2304 },
        @{ M = 64; K = 2048; N = 2304 },
        @{ M = 128; K = 2048; N = 2304 },
        @{ M = 256; K = 2048; N = 2304 },
        @{ M = 192; K = 2048; N = 4104 },
        @{ M = 255; K = 2048; N = 4104 },
        @{ M = 256; K = 4096; N = 4104 }
    )
    foreach ($tc in $threadConfigs) {
        foreach ($s in $configShapes) {
            Set-RunEnv $tc.T $tc.Mask $true
            $r = Invoke-Exe $Probe @("config", "$($s.M)", "$($s.K)", "$($s.N)")
            $hit = [bool]($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
            $hitLine = @($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled") | Select-Object -First 1
            $cfgLine = @($r.Lines | Where-Object { $_ -match "^M3CONFIG" }) | Select-Object -First 1
            $spBytes = ""
            if ($cfgLine -and $cfgLine -match "scratchpad_bytes=(\d+)") { $spBytes = $Matches[1] }
            $f = @{ M_blk = ""; N_blk = ""; K_blk = ""; M_chunks = ""; N_chunks = ""; K_chunks = ""; LDB = ""; wei_n_blk = ""; use_buffer_b = "" }
            if ($hitLine) {
                $sline = [string]$hitLine.Line
                foreach ($k in @("M_blk", "N_blk", "K_blk", "M_chunks", "N_chunks", "K_chunks", "LDB", "wei_n_blk", "use_buffer_b")) {
                    if ($sline -match ($k + "=([^,\s]+)")) { $f[$k] = $Matches[1] }
                }
            }
            $expectHit = Expected-PolicyHit $s.M $s.K $s.N $tc.T
            if ($hit -ne $expectHit) { $script:failures += ("config_{0}_{1}x{2}x{3}" -f $tc.Name, $s.M, $s.K, $s.N) }
            $script:configCsv += ("{0},{1},{2},{3}x{4}:{4}x{5},{6},{7},{8},{9},{10},{11},{12},{13},{14},{15},{16}" -f `
                $tc.Name, $tc.T, $tc.Mask, $s.M, $s.K, $s.N, $hit, $f.M_blk, $f.N_blk, $f.K_blk,
                $f.M_chunks, $f.N_chunks, $f.K_chunks, $f.LDB, $f.wei_n_blk, $f.use_buffer_b, $spBytes)
            Add-ProbeLog ("config_{0}_{1}x{2}x{3}" -f $tc.Name, $s.M, $s.K, $s.N) $r
        }
    }
    Write-Output ("config matrix rows: " + ($configCsv.Count - 1))

    # ------------------------------------------------------------------
    # E. Same-PD multi-thread sweep and M_chunks representative reference
    # ------------------------------------------------------------------
    $pdCases = @(
        @{ Label = "pd24_256x4096x4104"; T = 24; Mask = 0xFFFFFF; M = 256; K = 4096; N = 4104; Threads = "1,2,4,8,24" },
        @{ Label = "pd8_256x4096x4104"; T = 8; Mask = 0x5555; M = 256; K = 4096; N = 4104; Threads = "1,2,4,8,24" },
        @{ Label = "pd8_255x2049x2312"; T = 8; Mask = 0x5555; M = 255; K = 2049; N = 2312; Threads = "1,8" }
    )
    foreach ($p in $pdCases) {
        Set-RunEnv $p.T $p.Mask $true
        $r = Invoke-Exe $Probe @("pd_threads", "$($p.M)", "$($p.K)", "$($p.N)", $p.Threads)
        Add-ProbeLog $p.Label $r
        $createLine = @($r.Lines | Where-Object { $_ -match "^M3PDTHREADS_CREATE" }) | Select-Object -First 1
        $createT = ""; $sp = ""
        if ($createLine -and $createLine -match "create_threads=(\d+)") { $createT = $Matches[1] }
        if ($createLine -and $createLine -match "scratchpad_bytes=(\d+)") { $sp = $Matches[1] }
        $hit = [bool]($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
        if (-not $hit) { $script:failures += ($p.Label + "_nohit") }
        foreach ($l in ($r.Lines | Where-Object { $_ -match "^M3PDTHREADS threads=" })) {
            $t = ""; $active = ""; $used = ""; $status = ""
            if ($l -match "threads=(\d+)") { $t = $Matches[1] }
            if ($l -match "active_threads=(\d+)") { $active = $Matches[1] }
            if ($l -match "threads_used=(\d+)") { $used = $Matches[1] }
            if ($l -match "status=(\S+)") { $status = $Matches[1] }
            $ok = ($status -eq "PASS")
            if (-not $ok) { $script:failures += ("{0}_t{1}" -f $p.Label, $t) }
            $script:threadCsv += ("{0},{1},{2},{3},{4},{5},{6},{7}" -f $p.Label, $createT, $sp, $t, $active, $used, $status, $r.Rc)
        }
        Write-Output ("pd_threads {0} hit={1} rc={2} create_t={3} scratchpad={4}" -f $p.Label, $hit, $r.Rc, $createT, $sp)
    }

    $mchunkRef = @(
        @{ Label = "mchunk_256x4096x4104_1t"; T = 1; Mask = 0x1; M = 256; K = 4096; N = 4104 },
        @{ Label = "mchunk_256x4096x4104_T2"; T = 2; Mask = 0x5; M = 256; K = 4096; N = 4104 },
        @{ Label = "mchunk_256x4096x4104_T4"; T = 4; Mask = 0x55; M = 256; K = 4096; N = 4104 },
        @{ Label = "mchunk_256x4096x4104_P8"; T = 8; Mask = 0x5555; M = 256; K = 4096; N = 4104 },
        @{ Label = "mchunk_256x4096x4104_ALL24"; T = 24; Mask = 0xFFFFFF; M = 256; K = 4096; N = 4104 },
        @{ Label = "mchunk_192x2048x4104_ALL24"; T = 24; Mask = 0xFFFFFF; M = 192; K = 2048; N = 4104 },
        @{ Label = "mchunk_255x2048x4104_P8"; T = 8; Mask = 0x5555; M = 255; K = 2048; N = 4104 },
        @{ Label = "mchunk_255x2048x4104_ALL24"; T = 24; Mask = 0xFFFFFF; M = 255; K = 2048; N = 4104 }
    )
    foreach ($c in $mchunkRef) {
        Set-RunEnv $c.T $c.Mask $true
        $r = Invoke-Exe $Probe @("reference", "$($c.M)", "$($c.K)", "$($c.N)", "0")
        $hit = [bool]($r.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
        $line = @($r.Lines | Where-Object { $_ -match "^M2REF" }) | Select-Object -Last 1
        $status = if ($line -and $line -match "status=(\S+)") { $Matches[1] } else { "NO_LINE" }
        $ok = ($r.Rc -eq 0) -and ($status -eq "PASS") -and $hit
        if (-not $ok) { $script:failures += $c.Label }
        Add-ProbeLog $c.Label $r
        $script:probeCsv += ("mchunks,{0},{1}x{2}:{2}x{3},{4},{5},true,{6},{7},{8},{9}" -f `
            $c.Label, $c.M, $c.K, $c.N, $c.T, $c.Mask, $hit, $status, $r.Rc, ($line -replace ",", ";"))
        Write-Output ("mchunk_ref {0} hit={1} status={2} rc={3}" -f $c.Label, $hit, $status, $r.Rc)
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}

$probeLog | Set-Content -Path (Join-Path $OutDir "correctness_probe.log") -Encoding UTF8
$probeCsv | Set-Content -Path (Join-Path $OutDir "correctness_probe.csv") -Encoding UTF8
$modeCsv | Set-Content -Path (Join-Path $OutDir "correctness_modes.csv") -Encoding UTF8
$benchCsv | Set-Content -Path (Join-Path $OutDir "correctness_benchdnn.csv") -Encoding UTF8
$configCsv | Set-Content -Path (Join-Path $OutDir "correctness_config.csv") -Encoding UTF8
$threadCsv | Set-Content -Path (Join-Path $OutDir "correctness_threads.csv") -Encoding UTF8
$summary = @()
$summary += ("probe cases: " + ($refCases.Count + $modeShapes.Count * $modeList.Count + 5))
$summary += ("benchdnn cases: " + $benchCases.Count)
$summary += ("config rows: " + ($configCsv.Count - 1))
$summary += ("failures: " + $(if ($failures.Count -gt 0) { $failures -join "," } else { "none" }))
$summary | Set-Content -Path (Join-Path $OutDir "summary_correctness.txt") -Encoding UTF8
$summary | ForEach-Object { Write-Output $_ }
if ($failures.Count -gt 0) { exit 1 }
exit 0
