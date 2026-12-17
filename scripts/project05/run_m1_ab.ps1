param(
    [string]$Benchdnn = "D:\_w05_m1_exp\build\win-release\tests\benchdnn\Release\benchdnn.exe",
    [string]$ShapesFile = "D:\oneDNN-CPU-Performance-Engineering\scripts\project05\m1_shapes_final_ab.txt",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m1",
    [string]$TagPrefix = "m1_ab",
    [int]$Pairs = 5,
    [int]$MaxMs = 80,
    [string]$VariantEnv = "ONEDNN_M1_COPYB_MODE",
    [string]$VariantValue = "policy",
    [string]$Config = "P8",
    [int]$Threads = 8,
    [int64]$Mask = 0x5555
)

$ErrorActionPreference = "Stop"
$template = "%impl%|%desc%|%-ctime%|%+ctime%|%-time%|%0time%|%+time%|%-Gflops%|%0Gflops%"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$csvPath = Join-Path $OutDir ("perf_" + $TagPrefix + ".csv")
"variant,pair,order,impl,desc,min_ms,avg_ms,max_ms,min_gflops" | Set-Content -Path $csvPath -Encoding UTF8

$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVariant = [Environment]::GetEnvironmentVariable($VariantEnv)

function Invoke-Variant {
    param([string]$Variant, [int]$Pair, [int]$Order)
    if ($Variant -eq "cand") {
        Set-Item -Path ("Env:" + $VariantEnv) -Value $VariantValue
    } else {
        Remove-Item -Path ("Env:" + $VariantEnv) -ErrorAction SilentlyContinue
    }
    $env:OMP_NUM_THREADS = [string]$Threads
    $proc.ProcessorAffinity = [IntPtr]$Mask
    $args = @(
        "--matmul", "--mode=P", "--dt=f32",
        "--stag=ab", "--wtag=ab", "--dtag=ab",
        "--max-ms-per-prb=$MaxMs",
        "--perf-template=$template",
        "--batch=$ShapesFile"
    )
    $lines = & $Benchdnn @args 2>&1
    $rawFile = Join-Path $OutDir ("perf_" + $TagPrefix + "_" + $Variant + "_pair" + $Pair + ".log")
    $lines | Set-Content -Path $rawFile -Encoding UTF8
    foreach ($line in $lines) {
        $s = [string]$line
        if ($s -like "perf,*") { continue }
        $parts = $s -split "\|"
        if ($parts.Count -eq 9 -and $parts[0] -match "matmul") {
            $row = "{0},{1},{2},{3},{4},{5},{6},{7},{8}" -f `
                $Variant, $Pair, $Order, $parts[0], $parts[1], $parts[4], $parts[5], $parts[6], $parts[7]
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
        Write-Output ("pair {0} done ({1} then {2})" -f $pair, $first, $second)
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVariant) { Remove-Item -Path ("Env:" + $VariantEnv) -ErrorAction SilentlyContinue } else { Set-Item -Path ("Env:" + $VariantEnv) -Value $oldVariant }
}
