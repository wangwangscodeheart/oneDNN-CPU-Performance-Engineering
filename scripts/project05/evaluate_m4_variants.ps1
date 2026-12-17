param(
    [string]$OutCsv = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m4\model\m4_variant_eval.csv"
)
$ErrorActionPreference = "Stop"
$root = "D:\oneDNN-CPU-Performance-Engineering"
$model = Import-Csv (Join-Path $root "docs\project05\evidence\m4\model\model_m4_config.csv")
$modelMap = @{}
foreach ($row in $model) { $key = $row.config + "|" + $row.shape; $modelMap[$key] = $row }

function Load-Summary([string]$path, [string]$configName, [int]$threads, [int]$priority) {
    $result = @()
    if (-not (Test-Path $path)) { return $result }
    foreach ($line in Get-Content $path) {
        if ($line -notmatch "\|") { continue }
        $parts = @($line -split "\|" | ForEach-Object { $_.Trim() })
        if ($parts.Count -lt 9 -or $parts[0] -eq "shape") { continue }
        $sp = 0.0
        if ($parts[5] -match "^([0-9.]+)x$") { $sp = [double]$Matches[1] } else { continue }
        $result += [pscustomobject]@{ shape = $parts[0]; config = $configName; threads = $threads; speedup_A = $sp; source = $path; priority = $priority }
    }
    return $result
}

$rows = @()
$perf = Join-Path $root "docs/project05/evidence/m4/perf"
$rows += Load-Summary (Join-Path $perf "summary_m4_phasec_P8.txt") "P8" 8 10
$rows += Load-Summary (Join-Path $perf "summary_m4_phasec_ALL24.txt") "ALL24" 24 10
foreach ($cfg in @(@{n="1t";t=1},@{n="T2";t=2},@{n="T4";t=4},@{n="P16";t=16},@{n="E8";t=8},@{n="MIX16";t=16},@{n="DEFAULT";t=24})) {
    $rows += Load-Summary (Join-Path $perf ("summary_m4_phasee_" + $cfg.n + ".txt")) $cfg.n $cfg.t 8
}
$rows += Load-Summary (Join-Path $perf "summary_m4_disc3_P8.txt") "P8" 8 1
$rows += Load-Summary (Join-Path $perf "summary_m4_disc3_ALL24.txt") "ALL24" 24 1

$byKey = @{}
foreach ($r in $rows) {
    if (-not $byKey.ContainsKey($r.config)) { $byKey[$r.config] = @{} }
    $existing = $byKey[$r.config][$r.shape]
    if ($null -eq $existing -or $r.priority -gt $existing.priority) {
        $byKey[$r.config][$r.shape] = $r
    }
}

$l3 = 31457280.0
$targetShapes = @(Get-Content (Join-Path $root "scripts/project05/m2_shapes_target.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$valShapes = @(Get-Content (Join-Path $root "scripts/project05/m2_shapes_validation.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$out = @("config,shape,threads,A_speedup,W_MB,span_MB,cache_resident,q_flops_per_copy_byte,M_chunks,hit_A,V1_keep,V1_pred,V2_keep,V2_pred,V3_keep,V3_pred")
foreach ($cfg in $byKey.Keys) {
    foreach ($shape in $byKey[$cfg].Keys) {
        $r = $byKey[$cfg][$shape]
        $key = $cfg + "|" + $shape
        $m = $modelMap[$key]
        $hit = $false; $W = 0.0; $q = 0.0; $mc = 0
        if ($m) {
            $hit = ($m.hit_A -eq "True")
            $W = [double]$m.weight_bytes_logical
            if ($hit) { $q = [double]$m.flops_per_copy_byte; $mc = [int64]$m.M_chunks }
        }
        $cacheResident = $false
        $v1s = $false; $v2s = $false; $v3s = $false
        $v1k = $true; $v2k = $true; $v3k = $true
        if ($hit) {
            $cacheResident = ($W -le $l3)
            if ($cacheResident) {
                $v1k = ($q -ge 8.0)
                $thr = if ($r.threads -le 12) { 8.0 } else { 16.0 }
                $v2k = ($q -ge $thr)
                $v3k = ($q -ge 12.0)
            }
            $v1s = if ($v1k) { $r.speedup_A } else { 1.0 }
            $v2s = if ($v2k) { $r.speedup_A } else { 1.0 }
            $v3s = if ($v3k) { $r.speedup_A } else { 1.0 }
        } else {
            $v1s = $r.speedup_A; $v2s = $r.speedup_A; $v3s = $r.speedup_A
        }
        $out += ("{0},{1},{2},{3:F4},{4:F2},{5:F2},{6},{7:F3},{8},{9},{10},{11:F4},{12},{13:F4},{14},{15:F4}" -f `
            $cfg,$shape,$r.threads,$r.speedup_A,($W/1MB),($W/1MB),$cacheResident,$q,$mc,$hit,`
            $v1k,$v1s,$v2k,$v2s,$v3k,$v3s)
    }
}
$enc = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines($OutCsv, $out, $enc)

$data = $out | Select-Object -Skip 1 | ForEach-Object {
    $p = $_ -split ","
    [pscustomobject]@{ config=$p[0]; shape=$p[1]; threads=[int]$p[2]; A=[double]$p[3]; W=[double]$p[4]; hit=($p[9] -eq "True"); q=[double]$p[7]; v1k=($p[10] -eq "True"); v1=[double]$p[11]; v2k=($p[12] -eq "True"); v2=[double]$p[13]; v3k=($p[14] -eq "True"); v3=[double]$p[15] }
}
function Stats([string]$label, $subset) {
    $hitRows = @($subset | Where-Object { $_.hit })
    Write-Output ("=== " + $label + " (hit rows=" + $hitRows.Count + ") ===")
    foreach ($v in @("A","v1","v2","v3")) {
        $vals = @($hitRows | ForEach-Object { $_.$v })
        if ($vals.Count -eq 0) { continue }
        $sorted = @($vals | Sort-Object)
        $med = $sorted[[int][math]::Floor($sorted.Count/2)]
        $geo = [math]::Exp((($vals | ForEach-Object { [math]::Log($_) } | Measure-Object -Average).Average))
        $wins = @($vals | Where-Object { $_ -ge 1.05 }).Count
        $loss = @($vals | Where-Object { $_ -le 0.95 }).Count
        $worst = $sorted[0]
        Write-Output ("{0,-3} median={1:F3} geomean={2:F3} worst={3:F3} ge1.05={4}/{5} le0.95={6}" -f $v,$med,$geo,$worst,$wins,$vals.Count,$loss)
    }
}
Stats "ALL discovery measured" $data
Stats "P8 only" @($data | Where-Object { $_.config -eq "P8" })
Stats "ALL24 only" @($data | Where-Object { $_.config -eq "ALL24" })
Stats "M2 target (all configs)" @($data | Where-Object { $targetShapes -contains $_.shape })
Stats "M2 validation (all configs)" @($data | Where-Object { $valShapes -contains $_.shape })
Write-Output "=== Hit rows becoming below 0.95 under V2 ==="
$data | Where-Object { $_.hit -and $_.v2 -le 0.95 } | Sort-Object v2 | Format-Table config,shape,A,q,v2k,v2 -AutoSize | Out-String -Width 160
Write-Output "=== V2 declined rows with A>=1.05 (lost wins) ==="
$data | Where-Object { $_.hit -and -not $_.v2k -and $_.A -ge 1.05 } | Sort-Object A -Descending | Format-Table config,shape,threads,A,W,q,V1_keep -AutoSize | Out-String -Width 160
