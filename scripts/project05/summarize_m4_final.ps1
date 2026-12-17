param(
    [string]$Root = "D:\oneDNN-CPU-Performance-Engineering"
)
$ErrorActionPreference = "Stop"
$perf = Join-Path $Root "docs\project05\evidence\m4\perf"
$model = Import-Csv (Join-Path $Root "docs\project05\evidence\m4\model\model_m4B_config.csv")

function Is-Pow2([int64]$v) { return ($v -gt 0) -and (($v -band ($v - 1)) -eq 0) }
function Domain([int64]$M, [int64]$K, [int64]$N) {
    return (($M -gt 1) -and ($M -le 256) -and ($N -ge 2304) -and ($K -ge 2048) -and
        (($N % 8) -eq 0) -and (-not (Is-Pow2 $N)))
}
function Read-Summary([string]$path) {
    $map = @{}
    foreach ($line in Get-Content $path) {
        if ($line -notmatch "\|" -or $line -match "^shape") { continue }
        $p = @($line -split "\|" | ForEach-Object { $_.Trim() })
        if ($p.Count -lt 11) { continue }
        if ($p[5] -notmatch "^([0-9.]+)x$") { continue }
        $map[$p[0]] = [pscustomobject]@{
            base = [double]$p[1]; base_range = $p[2]; cand = [double]$p[3]; cand_range = $p[4];
            speedup = [double]$Matches[1]; speedup_range = $p[6];
            base_gf = [double]$p[7]; cand_gf = [double]$p[8];
            base_ctime = [double]$p[9]; cand_ctime = [double]$p[10]
        }
    }
    return $map
}
$meta = @{}
foreach ($line in Get-Content (Join-Path $Root "scripts\project05\m4_shapes_final_matrix.txt")) {
    $s = $line.Trim()
    if ($s -match "^(\d+)x(\d+):(\d+)x(\d+)$") {
        $meta[$s] = @{ M = [int64]$Matches[1]; K = [int64]$Matches[2]; N = [int64]$Matches[4] }
    }
}
$target = @(Get-Content (Join-Path $Root "scripts/project05/m2_shapes_target.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$m2val = @(Get-Content (Join-Path $Root "scripts/project05/m2_shapes_validation.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$m3val = @(Get-Content (Join-Path $Root "scripts/project05/m3_shapes_validation.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$holdout = @(Get-Content (Join-Path $Root "scripts/project05/m4_shapes_holdout.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$nontarget = @(Get-Content (Join-Path $Root "scripts/project05/m2_shapes_nontarget.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })

foreach ($cfg in @("P8", "ALL24")) {
    $b = Read-Summary (Join-Path $perf ("summary_m4_final_B_" + $cfg + ".txt"))
    $a = Read-Summary (Join-Path $perf ("summary_m4_final_A_" + $cfg + ".txt"))
    $modelCfg = @{}
    foreach ($r in $model) { if ($r.config -eq $cfg) { $modelCfg[$r.shape] = $r } }
    $rows = @()
    foreach ($shape in $meta.Keys) {
        $m = $meta[$shape]; $rb = $b[$shape]; $ra = $a[$shape]; $rm = $modelCfg[$shape]
        if (-not $rb) { continue }
        $dom = Domain $m.M $m.K $m.N
        $hitB = $false; $copyBytes = 0; $scrB = ""; $q = ""
        if ($rm) {
            $hitB = ($rm.hit_A -eq "True")
            $copyBytes = if ($hitB) { [double]$rm.copy_bytes } else { 0 }
            $scrB = $rm.cand_scratchpad_bytes; $q = $rm.flops_per_copy_byte
        }
        $decision = if (-not $dom) { "OUT_OF_DOMAIN" } elseif ($hitB) { "ENABLE" } else { "FALLBACK" }
        $rows += [pscustomobject]@{
            config = $cfg; shape = $shape; M = $m.M; K = $m.K; N = $m.N; domain = $dom; decision = $decision
            q = $q; B_copy_bytes = $copyBytes; scratchpad_B = $scrB
            base_ms_B = $rb.base; base_range_B = $rb.base_range; candB_ms = $rb.cand; candB_range = $rb.cand_range
            speedup_B = $rb.speedup; range_B = $rb.speedup_range; base_GF = $rb.base_gf; candB_GF = $rb.cand_gf
            speedup_A = if ($ra) { $ra.speedup } else { "" }; base_ms_A = if ($ra) { $ra.base } else { "" }
            candA_ms = if ($ra) { $ra.cand } else { "" }; range_A = if ($ra) { $ra.speedup_range } else { "" }
            ctime_base_B = $rb.base_ctime; ctime_B = $rb.cand_ctime
        }
    }
    $csv = Join-Path $Root ("docs\project05\evidence\m4\model\final_joined_" + $cfg + ".csv")
    $enc = New-Object System.Text.UTF8Encoding($false)
    $header = ($rows[0].PSObject.Properties | ForEach-Object { $_.Name }) -join ","
    $lines = @($header)
    foreach ($r in $rows) {
        $lines += (($r.PSObject.Properties | ForEach-Object { [string]$_.Value }) -join ",")
    }
    [System.IO.File]::WriteAllLines($csv, $lines, $enc)

    function Print-Stats([string]$label, $subset) {
        $subset = @($subset)
        if ($subset.Count -eq 0) { return }
        $bvals = @($subset | ForEach-Object { [double]$_.speedup_B } | Sort-Object)
        $avals = @($subset | Where-Object { $_.speedup_A -ne "" } | ForEach-Object { [double]$_.speedup_A } | Sort-Object)
        $med = { param($x) if ($x.Count -eq 0) { 0 } else { $m = [int][math]::Floor($x.Count / 2); if ($x.Count % 2 -eq 1) { $x[$m] } else { ($x[$m-1] + $x[$m]) / 2 } } }
        $bgeo = if ($bvals.Count -gt 0) { [math]::Exp((($bvals | ForEach-Object { [math]::Log($_) } | Measure-Object -Average).Average)) } else { 0 }
        $ageo = if ($avals.Count -gt 0) { [math]::Exp((($avals | ForEach-Object { [math]::Log($_) } | Measure-Object -Average).Average)) } else { 0 }
        Write-Output ("{0,-22} n={1,3} | B: med={2:F3} geo={3:F3} min={4:F3} max={5:F3} ge1.05={6} le0.95={7} | A: med={8:F3} geo={9:F3} min={10:F3} max={11:F3} ge1.05={12} le0.95={13}" -f `
            $label, $subset.Count, (& $med $bvals), $bgeo, $bvals[0], $bvals[$bvals.Count-1],
            @($bvals | Where-Object { $_ -ge 1.05 }).Count, @($bvals | Where-Object { $_ -le 0.95 }).Count,
            (& $med $avals), $ageo, $(if($avals.Count){$avals[0]}else{0}), $(if($avals.Count){$avals[$avals.Count-1]}else{0}),
            @($avals | Where-Object { $_ -ge 1.05 }).Count, @($avals | Where-Object { $_ -le 0.95 }).Count)
    }
    Write-Output ("=== FINAL MATRIX " + $cfg + " ===")
    Print-Stats "ALL" $rows
    Print-Stats "M2 target" @($rows | Where-Object { $target -contains $_.shape })
    Print-Stats "M2 validation" @($rows | Where-Object { $m2val -contains $_.shape })
    Print-Stats "M3 validation" @($rows | Where-Object { $m3val -contains $_.shape })
    Print-Stats "Holdout domain" @($rows | Where-Object { $holdout -contains $_.shape })
    Print-Stats "ENABLE" @($rows | Where-Object { $_.decision -eq "ENABLE" })
    Print-Stats "FALLBACK" @($rows | Where-Object { $_.decision -eq "FALLBACK" })
    Print-Stats "OUT_OF_DOMAIN" @($rows | Where-Object { $_.decision -eq "OUT_OF_DOMAIN" })
    Print-Stats "non-target list" @($rows | Where-Object { $nontarget -contains $_.shape })
    Write-Output "--- ENABLE rows with speedup_B < 0.95 ---"
    @($rows | Where-Object { $_.decision -eq "ENABLE" -and [double]$_.speedup_B -lt 0.95 }) | Sort-Object speedup_B | Format-Table shape,speedup_B,range_B,q,base_ms_B,candB_ms -AutoSize | Out-String -Width 160
    Write-Output "--- FALLBACK rows with speedup_B < 0.95 ---"
    @($rows | Where-Object { $_.decision -eq "FALLBACK" -and [double]$_.speedup_B -lt 0.95 }) | Sort-Object speedup_B | Format-Table shape,speedup_B,range_B,base_ms_B,candB_ms,speedup_A -AutoSize | Out-String -Width 160
    Write-Output "--- OUT_OF_DOMAIN rows with speedup_B < 0.95 ---"
    @($rows | Where-Object { $_.decision -eq "OUT_OF_DOMAIN" -and [double]$_.speedup_B -lt 0.95 }) | Sort-Object speedup_B | Format-Table shape,speedup_B,range_B,base_ms_B,candB_ms -AutoSize | Out-String -Width 160
}
