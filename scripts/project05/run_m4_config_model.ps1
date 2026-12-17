param(
    [string]$ShapesFile = "D:\oneDNN-CPU-Performance-Engineering\scripts\project05\m4_shapes_regression.txt",
    [string]$CandProbe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m4-probe-a\Release\m2_probe.exe",
    [string]$BaseProbe = "D:\oneDNN-CPU-Performance-Engineering\build\tools\m4-probe-u\Release\m2_probe.exe",
    [string]$OutCsv = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence\m4\model\model_m4_config.csv",
    [string]$Configs = "P8:8:0x5555;ALL24:24:0xFFFFFF;E8:8:0xFF0000;1t:1:0x1;T4:4:0x55"
)
$ErrorActionPreference = "Stop"
$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutCsv) | Out-Null
$rows = @("config,threads,mask,shape,M,K,N,flops,weight_bytes_logical,hit_A,base_hit_copy,base_scratchpad_bytes,cand_scratchpad_bytes,M_blk,N_blk,K_blk,M_chunks,N_chunks,K_chunks,LDB,wei_n_blk,use_buffer_b,copy_calls,copy_bytes,flops_per_copy_byte,buf_b_per_thread")

function Parse-Probe([string]$probe, [int64]$M, [int64]$K, [int64]$N) {
    $out = & $probe config $M $K $N 2>&1
    $lines = @($out | ForEach-Object { [string]$_ })
    $cfg = @($lines | Where-Object { $_ -match "^M3CONFIG" }) | Select-Object -First 1
    $hitLine = @($lines | Where-Object { $_ -match "avx2_f32_plain_b_copy:enabled" }) | Select-Object -First 1
    $sp = 0
    if ($cfg -and $cfg -match "scratchpad_bytes=(\d+)") { $sp = [int64]$Matches[1] }
    $f = @{ hit = [bool]$hitLine; sp = $sp }
    if ($hitLine) {
        $s = [string]$hitLine
        foreach ($key in @("M_blk","N_blk","K_blk","M_chunks","N_chunks","K_chunks","LDB","wei_n_blk","use_buffer_b")) {
            if ($s -match ($key + "=([^,\s]+)")) { $f[$key] = $Matches[1] }
        }
    }
    return $f
}

try {
    foreach ($cfgSpec in ($Configs -split ";")) {
        $parts = $cfgSpec -split ":"
        $cname = $parts[0]; $threads = [int]$parts[1]; $mask = [int64]$parts[2]
        $env:OMP_NUM_THREADS = [string]$threads
        $env:ONEDNN_VERBOSE = "dispatch"
        $proc.ProcessorAffinity = [IntPtr]$mask
        foreach ($raw in Get-Content $ShapesFile) {
            $line = ([string]$raw).Trim()
            if ($line -eq "" -or $line.StartsWith("#")) { continue }
            if ($line -notmatch "^(\d+)x(\d+):(\d+)x(\d+)$") { continue }
            $M = [int64]$Matches[1]; $K = [int64]$Matches[2]; $N = [int64]$Matches[4]
            $c = Parse-Probe $CandProbe $M $K $N
            $b = Parse-Probe $BaseProbe $M $K $N
            $flops = [double]2 * $M * $N * $K
            $wbytes = [double]$K * $N * 4
            $baseHitCopy = ($b.sp -gt 65536)
            $mb = ""; $nb = ""; $kb = ""; $mc = ""; $nc = ""; $kc = ""; $ldb = ""; $wn = ""; $ubb = ""
            $calls = 0; $cbytes = 0; $bufb = 0; $fpb = ""
            if ($c.hit) {
                $mb = $c.M_blk; $nb = $c.N_blk; $kb = $c.K_blk; $mc = $c.M_chunks; $nc = $c.N_chunks; $kc = $c.K_chunks; $ldb = $c.LDB; $wn = $c.wei_n_blk; $ubb = $c.use_buffer_b
                $calls = [int64]$mc * [int64]$nc * [int64]$kc
                $cbytes = [double]$mc * [int64]$nc * $K * [int64]$wn * 4
                if ($cbytes -gt 0) { $fpb = [math]::Round($flops / $cbytes, 4) }
                $kbv = [int64]$kb
                $kbr = [int64]([math]::Ceiling($kbv / 16.0) * 16)
                $nbr = [math]::Max([int64]$nb, [int64]$ldb)
                $bufb = 4 * $nbr * $kbr
            }
            $rows += ("{0},{1},{2},{3},{4},{5},{6},{7:F0},{8:F0},{9},{10},{11},{12},{13},{14},{15},{16},{17},{18},{19},{20},{21},{22},{23:F0},{24},{25}" -f `
                $cname,$threads,$mask,$line,$M,$K,$N,$flops,$wbytes,$c.hit,$baseHitCopy,$b.sp,$c.sp,$mb,$nb,$kb,$mc,$nc,$kc,$ldb,$wn,$ubb,$calls,$cbytes,$fpb,$bufb)
        }
        Write-Output ("config " + $cname + " done")
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}
$enc = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines($OutCsv, $rows, $enc)
Write-Output ("wrote " + $rows.Count + " lines to " + $OutCsv)
