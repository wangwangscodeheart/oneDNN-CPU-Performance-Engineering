param(
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m2",
    [string]$TagPrefix = "m2_target_P8"
)
$ErrorActionPreference = "Stop"
function Med($a) {
    $x = @($a | ForEach-Object { [double]$_ } | Sort-Object)
    if ($x.Count -eq 0) { return 0 }
    $m = [int][math]::Floor($x.Count / 2)
    if ($x.Count % 2 -eq 1) { return $x[$m] }
    return ($x[$m - 1] + $x[$m]) / 2
}
function Rng($a) {
    $x = @($a | ForEach-Object { [double]$_ } | Sort-Object)
    return ("{0:F4}-{1:F4}" -f $x[0], $x[$x.Count - 1])
}
$csv = Join-Path $OutDir ("perf_" + $TagPrefix + ".csv")
$r = Import-Csv $csv
$pairs = @($r | Select-Object -ExpandProperty pair -Unique)
$lines = @("shape | base_med_ms | base_range | cand_med_ms | cand_range | paired_speedup_med | speedup_range | base_GF | cand_GF | base_ctime_ms | cand_ctime_ms")
foreach ($d in ($r | Select-Object -ExpandProperty desc -Unique)) {
    $av = @($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "base" } | ForEach-Object { $_.min_ms })
    $bv = @($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "cand" } | ForEach-Object { $_.min_ms })
    $ratios = @()
    foreach ($p in $pairs) {
        $a = ($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "base" -and $_.pair -eq $p }).min_ms
        $b = ($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "cand" -and $_.pair -eq $p }).min_ms
        if ($a -and $b) { $ratios += ([double]$a / [double]$b) }
    }
    $ag = Med @($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "base" } | ForEach-Object { $_.min_gflops })
    $bg = Med @($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "cand" } | ForEach-Object { $_.min_gflops })
    $ac = Med @($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "base" } | ForEach-Object { $_.min_ctime_ms })
    $bc = Med @($r | Where-Object { $_.desc -eq $d -and $_.variant -eq "cand" } | ForEach-Object { $_.min_ctime_ms })
    $lines += ("{0} | {1:F4} | {2} | {3:F4} | {4} | {5:F3}x | {6} | {7:F1} | {8:F1} | {9:F4} | {10:F4}" -f `
        $d, (Med $av), (Rng $av), (Med $bv), (Rng $bv), (Med $ratios), (Rng $ratios), $ag, $bg, $ac, $bc)
}
$outFile = Join-Path $OutDir ("summary_" + $TagPrefix + ".txt")
$lines | Set-Content -Path $outFile -Encoding UTF8
$lines
