param(
    [string]$Evidence = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence"
)

function Med {
    param($arr)
    $a = @($arr | ForEach-Object { [double]$_ } | Sort-Object)
    if ($a.Count -eq 0) { return 0.0 }
    $mid = [int][math]::Floor($a.Count / 2)
    if ($a.Count % 2 -eq 1) { return $a[$mid] }
    return ($a[$mid - 1] + $a[$mid]) / 2.0
}

function GetMedianField($rows, $field) {
    return Med ($rows | ForEach-Object { $_.$field })
}

$out = @()

# Baseline full table
$rows = Import-Csv (Join-Path $Evidence "perf_baseline.csv")
$out += "# Baseline perf summary (corrected median of per-process min/avg; f32 ab/ab/ab, 3 processes)"
$out += ""
$out += "| config | shape | impl | median_min_ms | median_avg_ms | median_min_GFLOPS | median_cold_ctime_ms |"
$out += "|---|---|---|---:|---:|---:|---:|"
$shapeOrder = '7x13:13x9','32x32:32x32','64x64:64x64','64x256:256x64','128x128:128x64','128x128:128x128','512x512:512x512','1024x512:512x1024','1024x1024:1024x1024','2048x2048:2048x2048','4096x1024:1024x4096','4096x4096:4096x4096','33x65:65x17','127x129:129x63','257x513:513x257','1000x1000:1000x1000','1023x1025:1025x769','1x4096:4096x4096','4096x4096:4096x1','32x4096:4096x4096','4096x4096:4096x32'
foreach ($cfg in '1t','P8','E8','P16','ALL24') {
    foreach ($sh in $shapeOrder) {
        $g = @($rows | Where-Object { $_.config -eq $cfg -and $_.desc -eq $sh })
        if ($g.Count -eq 0) { continue }
        $out += ("| {0} | {1} | {2} | {3:F4} | {4:F4} | {5:F1} | {6:F4} |" -f $cfg, $sh, $g[0].impl, (GetMedianField $g 'min_ms'), (GetMedianField $g 'avg_ms'), (GetMedianField $g 'min_gflops'), (GetMedianField $g 'max_ctime_ms'))
    }
}
$out | Set-Content (Join-Path $Evidence "summary_baseline.md") -Encoding UTF8

# Consolidated selected baseline
$out2 = @("shape | 1t_ms | P8_ms | E8_ms | P16_ms | ALL24_ms | 1t_GF | P8_GF | E8_GF | ALL24_GF")
foreach ($sh in $shapeOrder) {
    $line = $sh
    foreach ($cfg in '1t','P8','E8','P16','ALL24') {
        $g = @($rows | Where-Object { $_.config -eq $cfg -and $_.desc -eq $sh })
        $line += (" | {0:F4}" -f (GetMedianField $g 'min_ms'))
    }
    foreach ($cfg in '1t','P8','E8','ALL24') {
        $g = @($rows | Where-Object { $_.config -eq $cfg -and $_.desc -eq $sh })
        $line += (" | {0:F1}" -f (GetMedianField $g 'min_gflops'))
    }
    $out2 += $line
}
$out2 | Set-Content (Join-Path $Evidence "summary_baseline_compact.txt") -Encoding UTF8

# Small threads pinned
function WriteThreadTable($csvName, $outName, $configs, $title) {
    $r = Import-Csv (Join-Path $Evidence $csvName)
    $lines = @($title)
    $lines += ("shape | " + ($configs -join " | "))
    foreach ($d in ($r | Select-Object -ExpandProperty desc -Unique)) {
        $line = $d
        foreach ($c in $configs) {
            $g = @($r | Where-Object { $_.config -eq $c -and $_.desc -eq $d })
            if ($g.Count -gt 0) { $line += (" | {0:F4}" -f (GetMedianField $g 'min_ms')) } else { $line += " | -" }
        }
        $lines += $line
    }
    $lines | Set-Content (Join-Path $Evidence $outName) -Encoding UTF8
    $lines
}
WriteThreadTable "perf_small_threads.csv" "summary_small_threads.txt" @('1t','P4','P8','P16','ALL24') "Pinned small-thread median min_ms" | Out-Null
WriteThreadTable "perf_small_unpinned.csv" "summary_small_unpinned.txt" @('U1','U2','U4','U8','U16','U24') "Unpinned small-thread median min_ms" | Out-Null

# Small-M plain vs any
$a = Import-Csv (Join-Path $Evidence "perf_smallm_ab.csv")
$w = Import-Csv (Join-Path $Evidence "perf_smallm_wany.csv")
$s = @("shape | ab_min_ms | ab_GFLOPS | wany_min_ms | wany_GFLOPS | gap_ab_over_wany")
foreach ($d in ($a | Select-Object -ExpandProperty desc -Unique)) {
    $av = GetMedianField @($a | Where-Object { $_.desc -eq $d }) 'min_ms'
    $ag = GetMedianField @($a | Where-Object { $_.desc -eq $d }) 'min_gflops'
    $wv = GetMedianField @($w | Where-Object { $_.desc -eq $d }) 'min_ms'
    $wg = GetMedianField @($w | Where-Object { $_.desc -eq $d }) 'min_gflops'
    $s += ("{0} | {1:F3} | {2:F1} | {3:F3} | {4:F1} | {5:F2}x" -f $d, $av, $ag, $wv, $wg, ($av / $wv))
}
$s | Set-Content (Join-Path $Evidence "summary_smallm.txt") -Encoding UTF8
$s

# N-shape cliff
$na = Import-Csv (Join-Path $Evidence "perf_nshape_ab.csv")
$nw = Import-Csv (Join-Path $Evidence "perf_nshape_wany.csv")
$s = @("shape | ab_min_ms | wany_min_ms | gap")
foreach ($d in ($na | Select-Object -ExpandProperty desc -Unique)) {
    $av = GetMedianField @($na | Where-Object { $_.desc -eq $d }) 'min_ms'
    $wv = GetMedianField @($nw | Where-Object { $_.desc -eq $d }) 'min_ms'
    $s += ("{0} | {1:F3} | {2:F3} | {3:F2}x" -f $d, $av, $wv, ($av / $wv))
}
$s | Set-Content (Join-Path $Evidence "summary_nshape.txt") -Encoding UTF8
$s

# GEMV plain vs ba
$ga = Import-Csv (Join-Path $Evidence "perf_gemv_ab.csv")
$gb = Import-Csv (Join-Path $Evidence "perf_gemv_ba.csv")
$s = @("shape | cfg | ab_min_ms | ba_min_ms | ba_speedup | ab_GF | ba_GF")
foreach ($d in ($ga | Select-Object -ExpandProperty desc -Unique)) {
    foreach ($cfg in '1t','P8','ALL24') {
        $av = GetMedianField @($ga | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_ms'
        $bv = GetMedianField @($gb | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_ms'
        $ag = GetMedianField @($ga | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_gflops'
        $bg = GetMedianField @($gb | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_gflops'
        $s += ("{0} | {1} | {2:F4} | {3:F4} | {4:F2}x | {5:F1} | {6:F1}" -f $d, $cfg, $av, $bv, ($av / $bv), $ag, $bg)
    }
}
$s | Set-Content (Join-Path $Evidence "summary_gemv.txt") -Encoding UTF8
$s

# Batch3d
$b = Import-Csv (Join-Path $Evidence "perf_batch3d.csv")
$s = @("shape | 1t_ms | P8_ms | E8_ms | ALL24_ms | P8_GF")
foreach ($d in ($b | Select-Object -ExpandProperty desc -Unique)) {
    $line = $d
    foreach ($cfg in '1t','P8','E8','ALL24') {
        $line += (" | {0:F4}" -f (GetMedianField @($b | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_ms'))
    }
    $line += (" | {0:F1}" -f (GetMedianField @($b | Where-Object { $_.config -eq 'P8' -and $_.desc -eq $d }) 'min_gflops'))
    $s += $line
}
$s | Set-Content (Join-Path $Evidence "summary_batch3d.txt") -Encoding UTF8
$s

# Tag comparison ab vs wany subset
$aa = Import-Csv (Join-Path $Evidence "perf_ab_subset.csv")
$ww = Import-Csv (Join-Path $Evidence "perf_wany.csv")
$s = @("shape | cfg | ab_min_ms | wany_min_ms | speedup")
foreach ($d in ($aa | Select-Object -ExpandProperty desc -Unique)) {
    foreach ($cfg in '1t','P8','ALL24') {
        $av = GetMedianField @($aa | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_ms'
        $wv = GetMedianField @($ww | Where-Object { $_.config -eq $cfg -and $_.desc -eq $d }) 'min_ms'
        $s += ("{0} | {1} | {2:F4} | {3:F4} | {4:F2}x" -f $d, $cfg, $av, $wv, ($av / $wv))
    }
}
$s | Set-Content (Join-Path $Evidence "summary_tagcompare.txt") -Encoding UTF8

# Creation overhead P8
$s = @("shape | cold_ctime_med_ms | cached_ctime_med_ms | exec_med_ms | ratio")
foreach ($d in '7x13:13x9','33x65:65x17','64x64:64x64','128x128:128x128','512x512:512x512','1024x1024:1024x1024') {
    $g = @($rows | Where-Object { $_.config -eq 'P8' -and $_.desc -eq $d })
    $cold = GetMedianField $g 'max_ctime_ms'
    $hit = GetMedianField $g 'min_ctime_ms'
    $ex = GetMedianField $g 'min_ms'
    $s += ("{0} | {1:F3} | {2:F4} | {3:F4} | {4:F0}x" -f $d, $cold, $hit, $ex, ($cold / $ex))
}
$s | Set-Content (Join-Path $Evidence "summary_creation.txt") -Encoding UTF8
$s
