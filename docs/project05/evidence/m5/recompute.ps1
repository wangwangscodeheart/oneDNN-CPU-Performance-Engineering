$ErrorActionPreference = "Continue"
function Get-Median($arr) {
    if ($arr.Count -eq 0) { return 0 }
    $s = $arr | Sort-Object
    $n = $s.Count
    $mid = [int][math]::Floor($n / 2)
    if ($n % 2 -eq 1) { return [double]$s[$mid] }
    return (([double]$s[$mid-1] + [double]$s[$mid]) / 2)
}
function Parse-File($path, $thr) {
    $lines = Get-Content -LiteralPath $path -Encoding UTF8
    $speeds = @(); $countGe = 0; $regress = @(); $n = 0; $below1 = 0
    foreach ($raw in $lines) {
        $r = $raw.Trim()
        if ($r -eq "") { continue }
        if ($r -match "^shape\s*\|") { continue }   # header
        $p = $r -split "\|"
        if ($p.Count -lt 6) { continue }
        $desc = $p[0].Trim()
        $tok = $p[5].Trim()
        if ($tok -eq "") { continue }
        $tok = $tok -replace "x$",""
        $s = [double]::Parse($tok, [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture)
        $speeds += ,$s
        $n++
        if ($s -ge $thr) { $countGe++ }
        if ($s -lt 0.95) { $regress += ,($desc + "=" + $s.ToString("0.000")) }
        if ($s -lt 1.0) { $below1++ }
    }
    $med = Get-Median $speeds
    $min = ($speeds | Sort-Object)[0]
    $max = ($speeds | Sort-Object)[$speeds.Count-1]
    [pscustomobject]@{
        file = (Split-Path $path -Leaf); n = $n; median = $med; min = $min; max = $max;
        ge_thr = $countGe; thr = $thr; below_1 = $below1;
        regressions = ($regress -join "; ")
    }
}
$r1 = Parse-File "docs\project05\evidence\m4\perf\summary_m4_final_B_P8.txt" 1.058
$r2 = Parse-File "docs\project05\evidence\m4\perf\summary_m4_final_B_ALL24.txt" 1.094
$r1 | Format-List
$r2 | Format-List
