param(
    [string]$Benchdnn = "D:\oneDNN-CPU-Performance-Engineering\build\win-release\tests\benchdnn\Release\benchdnn.exe",
    [string]$ShapesFile = "D:\oneDNN-CPU-Performance-Engineering\scripts\project05\matmul_shapes.txt",
    [string]$OutDir = "D:\oneDNN-CPU-Performance-Engineering\docs\project05\evidence",
    [string]$TagPrefix = "baseline",
    [string]$Stag = "ab",
    [string]$Wtag = "ab",
    [string]$Dtag = "ab",
    [int]$Repeats = 3,
    [int]$MaxMs = 400,
    [string]$ConfigsCsv = "1t,P8,E8,P16,ALL24"
)

$ErrorActionPreference = "Stop"
$Configs = $ConfigsCsv -split "," | ForEach-Object { $_.Trim() }
$template = "%impl%|%desc%|%-ctime%|%+ctime%|%-time%|%0time%|%+time%|%-Gflops%|%0Gflops%"
$configTable = @{
    "1t"    = @{ threads = 1;  mask = [int64]0x1 }
    "P1"    = @{ threads = 1;  mask = [int64]0x1 }
    "P4"    = @{ threads = 4;  mask = [int64]0x55 }
    "P8"    = @{ threads = 8;  mask = [int64]0x5555 }
    "P16"   = @{ threads = 16; mask = [int64]0xFFFF }
    "E4"    = @{ threads = 4;  mask = [int64]0xF0000 }
    "E8"    = @{ threads = 8;  mask = [int64]0xFF0000 }
    "MIX16" = @{ threads = 16; mask = [int64]0xFF5555 }
    "ALL24" = @{ threads = 24; mask = [int64]0xFFFFFF }
    "P8E8"  = @{ threads = 16; mask = [int64]0xFF5555 }
    "U1"    = @{ threads = 1;  mask = [int64]0xFFFFFF }
    "U2"    = @{ threads = 2;  mask = [int64]0xFFFFFF }
    "U4"    = @{ threads = 4;  mask = [int64]0xFFFFFF }
    "U8"    = @{ threads = 8;  mask = [int64]0xFFFFFF }
    "U16"   = @{ threads = 16; mask = [int64]0xFFFFFF }
    "U24"   = @{ threads = 24; mask = [int64]0xFFFFFF }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$csvPath = Join-Path $OutDir ("perf_" + $TagPrefix + ".csv")
"config,threads,mask,repeat,impl,desc,min_ctime_ms,max_ctime_ms,min_ms,avg_ms,max_ms,min_gflops,avg_gflops" | Set-Content -Path $csvPath -Encoding UTF8

$proc = Get-Process -Id $PID
$oldAffinity = $proc.ProcessorAffinity
$oldOmp = $env:OMP_NUM_THREADS
$oldVerbose = $env:ONEDNN_VERBOSE
Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue
$env:ONEDNN_VERBOSE = $null

try {
    foreach ($cfg in $Configs) {
        if (-not $configTable.ContainsKey($cfg)) { throw "unknown config $cfg" }
        $threads = $configTable[$cfg].threads
        $mask = $configTable[$cfg].mask
        $env:OMP_NUM_THREADS = [string]$threads
        for ($rep = 1; $rep -le $Repeats; $rep++) {
            $proc.ProcessorAffinity = [IntPtr]$mask
            $args = @(
                "--matmul", "--mode=P", "--dt=f32",
                "--stag=$Stag", "--wtag=$Wtag", "--dtag=$Dtag",
                "--max-ms-per-prb=$MaxMs",
                "--perf-template=$template",
                "--batch=$ShapesFile"
            )
            $lines = & $Benchdnn @args 2>&1
            $rawFile = Join-Path $OutDir ("perf_" + $TagPrefix + "_" + $cfg + "_rep" + $rep + ".log")
            $lines | Set-Content -Path $rawFile -Encoding UTF8
            $rows = @()
            foreach ($line in $lines) {
                $s = [string]$line
                if ($s -like "perf,*") { continue }
                $parts = $s -split "\|"
                if ($parts.Count -eq 9 -and $parts[0] -match "matmul") {
                    $row = "{0},{1},0x{2:X},{3},{4},{5},{6},{7},{8},{9},{10},{11},{12}" -f `
                        $cfg, $threads, $mask, $rep, $parts[0], $parts[1], $parts[2], $parts[3], $parts[4], $parts[5], $parts[6], $parts[7], $parts[8]
                    Add-Content -Path $csvPath -Value $row -Encoding UTF8
                    $rows += $row
                }
            }
            Write-Output ("done cfg={0} rep={1} rows={2}" -f $cfg, $rep, $rows.Count)
        }
    }
}
finally {
    $proc.ProcessorAffinity = $oldAffinity
    if ($null -eq $oldOmp) { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue } else { $env:OMP_NUM_THREADS = $oldOmp }
    if ($null -eq $oldVerbose) { Remove-Item Env:ONEDNN_VERBOSE -ErrorAction SilentlyContinue } else { $env:ONEDNN_VERBOSE = $oldVerbose }
}
