param(
    [ValidateSet("G1", "G2", "G3", "G4", "all")]
    [string]$Section = "all",
    [string]$Workspace = "D:\oneDNN-CPU-Performance-Engineering",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m3\perf",
    [string]$BaseBenchdnn = "D:\oneDNN-CPU-Performance-Engineering\build\baseline-v3.14.2\benchdnn.exe",
    [string]$CandBenchdnn = "D:\oneDNN-CPU-Performance-Engineering\build\win-release\tests\benchdnn\Release\benchdnn.exe",
    [string]$Probe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe\Release\m2_probe.exe",
    [string]$BaselineProbe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m2-probe-baseline\m2_probe.exe"
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$abScript = Join-Path $Workspace "scripts\project05\run_m2_ab_bins.ps1"
$sumScript = Join-Path $Workspace "scripts\project05\summarize_m2_ab.ps1"
$summaryLines = @()
$modelRows = @("section,experiment,shape,threads,mask,hit,M_blk,N_blk,K_blk,M_chunks,N_chunks,K_chunks,LDB,wei_n_blk,use_buffer_b,copy_calls,copy_bytes,buf_b_per_thread,base_scratchpad_bytes,cand_scratchpad_bytes")
$failures = @()

function Invoke-ExeCapture([string]$exe, [string[]]$runArgs) {
    $out = & $exe @runArgs 2>&1
    $rc = $LASTEXITCODE
    $lines = @($out | ForEach-Object { [string]$_ })
    return [pscustomobject]@{ Rc = $rc; Lines = $lines; Text = ($lines -join "`n") }
}

function Add-ModelShapes([string]$section, [string]$experiment, [string]$shapesFile, [int]$threads, [int64]$mask) {
    $oldOmp = $env:OMP_NUM_THREADS
    $oldVerbose = $env:ONEDNN_VERBOSE
    try {
        $env:OMP_NUM_THREADS = [string]$threads
        $env:ONEDNN_VERBOSE = "dispatch"
        foreach ($raw in Get-Content $shapesFile) {
            $line = ([string]$raw).Trim()
            if ($line -eq "" -or $line.StartsWith("#")) { continue }
            if ($line -notmatch "^(\d+)x(\d+):(\d+)x(\d+)$") { continue }
            $M = [int64]$Matches[1]; $K = [int64]$Matches[2]; $N = [int64]$Matches[4]
            $cand = Invoke-ExeCapture $Probe @("config", "$M", "$K", "$N")
            $hit = [bool]($cand.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled")
            $cfgLine = @($cand.Lines | Where-Object { $_ -match "^M3CONFIG" }) | Select-Object -First 1
            $candSp = ""
            if ($cfgLine -and $cfgLine -match "scratchpad_bytes=(\d+)") { $candSp = $Matches[1] }
            $base = Invoke-ExeCapture $BaselineProbe @("config", "$M", "$K", "$N")
            $baseCfg = @($base.Lines | Where-Object { $_ -match "^M3CONFIG" }) | Select-Object -First 1
            $baseSp = ""
            if ($baseCfg -and $baseCfg -match "scratchpad_bytes=(\d+)") { $baseSp = $Matches[1] }
            $f = @{ M_blk = ""; N_blk = ""; K_blk = ""; M_chunks = ""; N_chunks = ""; K_chunks = ""; LDB = ""; wei_n_blk = ""; use_buffer_b = "" }
            if ($hit) {
                $hitLine = @($cand.Lines | Select-String -Pattern "avx2_f32_plain_b_copy:enabled") | Select-Object -First 1
                $sline = [string]$hitLine.Line
                foreach ($key in @("M_blk", "N_blk", "K_blk", "M_chunks", "N_chunks", "K_chunks", "LDB", "wei_n_blk", "use_buffer_b")) {
                    if ($sline -match ($key + "=([^,\s]+)")) { $f[$key] = $Matches[1] }
                }
            }
            $calls = 0; $bytes = 0; $bufb = 0
            if ($hit -and $f.M_chunks -ne "" -and $f.N_chunks -ne "" -and $f.K_chunks -ne "") {
                $mc = [int64]$f.M_chunks; $nc = [int64]$f.N_chunks; $kc = [int64]$f.K_chunks
                $wn = [int64]$f.wei_n_blk
                $calls = $mc * $nc * $kc
                $bytes = $mc * $nc * $K * $wn * 4
                if ($f.K_blk -ne "" -and $f.LDB -ne "" -and $f.N_blk -ne "") {
                    $kb = [int64]$f.K_blk; $nb = [int64]$f.N_blk; $ldb = [int64]$f.LDB
                    $kb_r = [int64]([math]::Ceiling($kb / 16.0) * 16)
                    $nb_r = [int64]$nb
                    if ($nb_r -lt $ldb) { $nb_r = $ldb }
                    $bufb = 4 * $nb_r * $kb_r
                }
            }
            $script:modelRows += ("{0},{1},{2}x{3}:{3}x{4},{5},{6},{7},{8},{9},{10},{11},{12},{13},{14},{15},{16},{17},{18},{19},{20},{21}" -f `
                $section, $experiment, $M, $K, $N, $threads, $mask, $hit, $f.M_blk, $f.N_blk, $f.K_blk,
                $f.M_chunks, $f.N_chunks, $f.K_chunks, $f.LDB, $f.wei_n_blk, $f.use_buffer_b,
                $calls, $bytes, $bufb, $baseSp, $candSp)
        }
    }
    finally {
        if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
        if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
    }
}

function Run-AbExperiment([string]$section, [string]$tag, [string]$name, [string]$shapeFile,
        [int]$threads, [int64]$mask, [int]$pairs, [int]$maxMs = 100) {
    Write-Output ("== perf {0} ({1}, threads={2}, mask=0x{3:X}, pairs={4}) ==" -f $tag, $name, $threads, $mask, $pairs)
    $abOut = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $abScript `
        -BaseBenchdnn $BaseBenchdnn -CandBenchdnn $CandBenchdnn -ShapesFile $shapeFile `
        -OutDir $OutDir -TagPrefix $tag -ConfigName $name -Pairs $pairs -MaxMs $maxMs `
        -Threads $threads -Mask $mask 2>&1
    if ($LASTEXITCODE -ne 0) {
        $script:failures += ("ab_" + $tag)
        $script:summaryLines += ("== perf " + $tag + " FAILED rc=" + $LASTEXITCODE)
        return
    }
    $sumOut = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $sumScript `
        -OutDir $OutDir -TagPrefix $tag 2>&1
    if ($LASTEXITCODE -ne 0) { $script:failures += ("summary_" + $tag) }
    $script:summaryLines += ("=== " + $tag + " (" + $name + ", threads=" + $threads + ", mask=0x" + ("{0:X}" -f $mask) + ", pairs=" + $pairs + ") ===")
    $script:summaryLines += @($sumOut | ForEach-Object { [string]$_ })
    Add-ModelShapes $section $name $shapeFile $threads $mask
}

$g1 = Join-Path $Workspace "scripts\project05\m3_shapes_g1.txt"
$g2 = Join-Path $Workspace "scripts\project05\m3_shapes_g2.txt"
$g3core = Join-Path $Workspace "scripts\project05\m3_shapes_g3_core.txt"
$g3kn = Join-Path $Workspace "scripts\project05\m3_shapes_g3_kn.txt"
$val = Join-Path $Workspace "scripts\project05\m3_shapes_validation.txt"
$ctrl = Join-Path $Workspace "scripts\project05\m3_shapes_controls.txt"

if ($Section -eq "all" -or $Section -eq "G1") {
    Run-AbExperiment "G1" "m3_g1_1t" "G1_1t" $g1 1 0x1 7
    Run-AbExperiment "G1" "m3_g1_T4" "G1_T4" $g1 4 0x55 7
    Run-AbExperiment "G1" "m3_g1_P8" "G1_P8" $g1 8 0x5555 7
    Run-AbExperiment "G1" "m3_g1_P16" "G1_P16" $g1 16 0xFFFF 7
    Run-AbExperiment "G1" "m3_g1_ALL24" "G1_ALL24" $g1 24 0xFFFFFF 7
    Run-AbExperiment "G1" "m3_g1_E8" "G1_E8" $g1 8 0xFF0000 7
    Run-AbExperiment "G1" "m3_g1_MIX16" "G1_MIX16" $g1 16 0xFF5555 7
}
if ($Section -eq "all" -or $Section -eq "G2") {
    Run-AbExperiment "G2" "m3_g2_P8" "G2_P8" $g2 8 0x5555 7
    Run-AbExperiment "G2" "m3_g2_ALL24" "G2_ALL24" $g2 24 0xFFFFFF 7
}
if ($Section -eq "all" -or $Section -eq "G3") {
    Run-AbExperiment "G3" "m3_g3_core_1t" "G3_1t" $g3core 1 0x1 7
    Run-AbExperiment "G3" "m3_g3_core_T2" "G3_T2" $g3core 2 0x5 7
    Run-AbExperiment "G3" "m3_g3_core_T4" "G3_T4" $g3core 4 0x55 7
    Run-AbExperiment "G3" "m3_g3_core_P8" "G3_P8" $g3core 8 0x5555 7
    Run-AbExperiment "G3" "m3_g3_core_ALL24" "G3_ALL24" $g3core 24 0xFFFFFF 7
    Run-AbExperiment "G3" "m3_g3_kn_P8" "G3_kn_P8" $g3kn 8 0x5555 5
    Run-AbExperiment "G3" "m3_g3_kn_ALL24" "G3_kn_ALL24" $g3kn 24 0xFFFFFF 5
}
if ($Section -eq "all" -or $Section -eq "G4") {
    Run-AbExperiment "G4" "m3_g4_val_P8" "G4_val_P8" $val 8 0x5555 7
    Run-AbExperiment "G4" "m3_g4_val_ALL24" "G4_val_ALL24" $val 24 0xFFFFFF 7
    Run-AbExperiment "G4" "m3_g4_ctrl_P8" "G4_ctrl_P8" $ctrl 8 0x5555 5
}

$summaryFile = if ($Section -eq "all") { Join-Path $OutDir "summary_adverse_perf.txt" } else { Join-Path $OutDir ("summary_perf_" + $Section + ".txt") }
$summaryLines | Set-Content -Path $summaryFile -Encoding UTF8
$modelFile = if ($Section -eq "all") { Join-Path $OutDir "perf_config_model.csv" } else { Join-Path $OutDir ("model_perf_" + $Section + ".csv") }
$modelRows | Set-Content -Path $modelFile -Encoding UTF8
Write-Output ("saved " + $summaryFile + " and " + $modelFile)
Write-Output ("failures: " + $(if ($failures.Count -gt 0) { $failures -join "," } else { "none" }))
if ($failures.Count -gt 0) { exit 1 }
exit 0
