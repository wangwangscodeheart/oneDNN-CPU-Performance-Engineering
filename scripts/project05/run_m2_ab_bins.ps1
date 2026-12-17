param(
    [string]$BaseBenchdnn = "D:\oneDNN-CPU-Performance-Engineering\build\baseline-v3.14.2\benchdnn.exe",
    [string]$CandBenchdnn = "D:\oneDNN-CPU-Performance-Engineering\build\win-release\tests\benchdnn\Release\benchdnn.exe",
    [string]$ShapesFile = "D:\oneDNN-CPU-Performance-Engineering\scripts\project05\m1_shapes_final_ab.txt",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m2",
    [string]$TagPrefix = "m2_ab",
    [string]$ConfigName = "P8",
    [int]$Pairs = 5,
    [int]$MaxMs = 100,
    [int]$Threads = 8,
    [int64]$Mask = 0x5555,
    [string]$ExtraArgs = "",
    [string]$Strides = ""
)

$ErrorActionPreference = "Stop"
$template = "%impl%|%desc%|%-ctime%|%+ctime%|%-time%|%0time%|%+time%|%-Gflops%|%0Gflops%"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$csvPath = Join-Path $OutDir ("perf_" + $TagPrefix + ".csv")
"variant,pair,order,config,threads,impl,desc,min_ctime_ms,max_ctime_ms,min_ms,avg_ms,max_ms,min_gflops,avg_gflops" | Set-Content -Path $csvPath -Encoding UTF8

$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE

function Invoke-Variant {
    param([string]$Variant, [int]$Pair, [int]$Order)
    $exe = if ($Variant -eq "cand") { $CandBenchdnn } else { $BaseBenchdnn }
    if ($Threads -gt 0) { $env:OMP_NUM_THREADS = [string]$Threads } else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue
    if ($Mask -gt 0) { $proc.ProcessorAffinity = [IntPtr]$Mask }
    $argsList = @(
        "--matmul", "--mode=P", "--dt=f32",
        "--max-ms-per-prb=$MaxMs",
        "--perf-template=$template"
    )
    if ($Strides -eq "") {
        $argsList += @("--stag=ab", "--wtag=ab", "--dtag=ab")
    }
    if ($ExtraArgs -ne "") { $argsList += ($ExtraArgs -split " ") }
    if ($Strides -ne "") { $argsList += ("--strides=" + $Strides) }
    $argsList += ("--batch=" + $ShapesFile)
    $lines = & $exe @argsList 2>&1
    $rawFile = Join-Path $OutDir ("perf_" + $TagPrefix + "_" + $Variant + "_pair" + $Pair + ".log")
    $lines | Set-Content -Path $rawFile -Encoding UTF8
    foreach ($line in $lines) {
        $s = [string]$line
        $parts = $s -split "\|"
        if ($parts.Count -eq 9 -and $parts[0] -match "matmul") {
            $row = "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11},{12},{13}" -f `
                $Variant, $Pair, $Order, $ConfigName, $Threads, $parts[0], $parts[1], $parts[2], $parts[3], $parts[4], $parts[5], $parts[6], $parts[7], $parts[8]
            Add-Content -Path $csvPath -Value $row -Encoding UTF8
        }
    }
}

try {
    for ($pair = 1; $pair -le $Pairs; $pair++) {
        $first = "base"; $second = "cand"
        if ($pair % 2 -eq 0) { $first = "cand"; $second = "base" }
        Invoke-Variant -Variant $first -Pair $pair -Order 1
        Invoke-Variant -Variant $second -Pair $pair -Order 2
        Write-Output ("{0} pair {1} done ({2} then {3})" -f $TagPrefix, $pair, $first, $second)
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}
