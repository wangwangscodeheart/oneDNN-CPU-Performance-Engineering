param(
    [string]$Benchdnn = "D:\oneDNN-CPU-Performance-Engineering\build\win-release\tests\benchdnn\Release\benchdnn.exe",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m2",
    [string]$TagPrefix = "m2_reg",
    [int]$Threads = 8,
    [int64]$Mask = 0x5555
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$exeDir = Split-Path -Parent $Benchdnn
$dll = Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $Benchdnn)))) "src\Release\dnnl.dll"
if (Test-Path $dll) { Copy-Item $dll $exeDir -Force }

# args are appended after: benchdnn --matmul --mode=C --dt=f32
$cases = @(
    # D1 target loads (all expected to hit the new policy)
    @{ Name = "target_32x4096x3072"; Shape = "32x4096:4096x3072"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_32x4096x4104"; Shape = "32x4096:4096x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_32x4096x4112"; Shape = "32x4096:4096x4112"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_32x4096x4160"; Shape = "32x4096:4096x4160"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_32x4096x6144"; Shape = "32x4096:4096x6144"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_64x4096x4104"; Shape = "64x4096:4096x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_128x4096x4104"; Shape = "128x4096:4096x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "target_256x4096x4104"; Shape = "256x4096:4096x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },

    # D2 threshold boundaries
    @{ Name = "m_1_gemv"; Shape = "1x2048:2048x4104"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "m_2"; Shape = "2x2048:2048x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "m_255"; Shape = "255x2048:2048x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "m_256"; Shape = "256x2048:2048x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "m_257"; Shape = "257x2048:2048x4104"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_2296"; Shape = "32x2048:2048x2296"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_2303"; Shape = "32x2048:2048x2303"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_2304"; Shape = "32x2048:2048x2304"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_2305"; Shape = "32x2048:2048x2305"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_2312"; Shape = "32x2048:2048x2312"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_2056"; Shape = "32x2048:2048x2056"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "n_pow2_4096"; Shape = "32x4096:4096x4096"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "k_2047"; Shape = "32x2047:2047x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "k_2048"; Shape = "32x2048:2048x2304"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "k_2049"; Shape = "32x2049:2049x2304"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "mchunks_1"; Shape = "32x2048:2048x2304"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "mchunks_2"; Shape = "128x2048:2048x2304"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "mchunks_8"; Shape = "256x4096:4096x4104"; Hit = $true; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--impl=brg_matmul:avx2") },

    # D3 layout / attribute / runtime fallback cases (must pass without new-policy hit)
    @{ Name = "wtag_ba"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ba", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "wtag_any"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=any", "--dtag=ab", "--impl=brg_matmul:avx2") },
    @{ Name = "bias"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--bia-dt=f32", "--bia_mask=2", "--impl=brg_matmul:avx2") },
    @{ Name = "post_relu"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=relu", "--impl=brg_matmul:avx2") },
    @{ Name = "post_sum"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=sum:1", "--impl=brg_matmul:avx2") },
    @{ Name = "post_binary"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--attr-post-ops=binary_add:f32:2", "--impl=brg_matmul:avx2") },
    @{ Name = "batch3d"; Shape = "4x16x2048:4x2048x2304"; Hit = $false; Args = @("--stag=abx", "--wtag=abx", "--dtag=abx", "--impl=brg_matmul:avx2") },
    @{ Name = "runtime_m"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--runtime_dims_masks=1:0") },
    @{ Name = "runtime_n"; Shape = "32x2048:2048x2304"; Hit = $false; Args = @("--stag=ab", "--wtag=ab", "--dtag=ab", "--runtime_dims_masks=0:2") },
    @{ Name = "strided_wei"; Shape = "32x2048:2048x2304"; Hit = $true; Args = @("--strides=:2336x1:", "--impl=brg_matmul:avx2") }
)

$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$csvPath = Join-Path $OutDir ("regression_" + $TagPrefix + ".csv")
"name,shape,expected_hit,actual_hit,pass,status_line,hit_line" | Set-Content -Path $csvPath -Encoding UTF8
$failures = @()
try {
    if ($Threads -gt 0) { $env:OMP_NUM_THREADS = [string]$Threads }
    else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    $env:ONEDNN_VERBOSE = "dispatch"
    if ($Mask -gt 0) { $proc.ProcessorAffinity = [IntPtr]$Mask }
    foreach ($c in $cases) {
        $argsList = @("--matmul", "--mode=C", "--dt=f32") + $c.Args + @($c.Shape)
        $logFile = Join-Path $OutDir ("reg_" + $TagPrefix + "_" + $c.Name + ".log")
        $out = & $Benchdnn @argsList 2>&1
        $out | Set-Content -Path $logFile -Encoding UTF8
        $hitLine = ($out | Select-String -Pattern "avx2_f32_plain_b_copy:enabled" | Select-Object -First 1)
        $actualHit = [bool]$hitLine
        $statusLine = ($out | Select-String -Pattern "tests:\d+ passed:\d+" | Select-Object -Last 1)
        $passed = $false
        if ($statusLine) {
            $s = $statusLine.Line
            $passed = ($s -match "tests:1 passed:1") -and ($s -match "failed:0")
        }
        $expectedHit = $c.Hit
        # Candidate B cost gate: cache-resident q=15.62 (<16) falls back when
        # the thread count exceeds the host physical-core count (12).
        $effectiveThreads = if ($Threads -gt 0) { $Threads } else { 24 }
        if ($c.Name -eq "n_2312" -and $effectiveThreads -gt 12) { $expectedHit = $false }
        $ok = $passed -and ($actualHit -eq $expectedHit)
        if (-not $ok) { $failures += $c.Name }
        $hitText = if ($hitLine) { $hitLine.Line } else { "" }
        $statusText = if ($statusLine) { $statusLine.Line } else { "no-status" }
        $row = "{0},{1},{2},{3},{4},{5},{6}" -f $c.Name, $c.Shape, $expectedHit, $actualHit, $ok, ($statusText -replace ",",";"), ($hitText -replace ",",";")
        Add-Content -Path $csvPath -Value $row -Encoding UTF8
        Write-Output ("{0} pass={1} hit={2}/{3} ok={4}" -f $c.Name, $passed, $actualHit, $c.Hit, $ok)
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}
if ($failures.Count -gt 0) {
    Write-Output ("FAILURES: " + ($failures -join ","))
    exit 1
}
Write-Output ("ALL PASS: " + $cases.Count + " cases")
exit 0
