param(
    [Parameter(Mandatory=$true)][string]$Exe,
    [string[]]$ExeArgs = @(),
    [string]$WorkDir = "C:\Users\hassa\inference\strixWin"
)
Set-Location $WorkDir
$before = @{}
Get-Process | ForEach-Object { $before[$_.Id] = $_.CPU }
$names = @{}
Get-Process | ForEach-Object { $names[$_.Id] = $_.ProcessName }
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $Exe @ExeArgs | ForEach-Object { "$_" }
$code = $LASTEXITCODE
$sw.Stop()
$wall = $sw.Elapsed.TotalSeconds
$bg = @{}
foreach ($p in Get-Process) {
    if ($before.ContainsKey($p.Id)) {
        $d = $p.CPU - $before[$p.Id]
        if ($d -gt 0.05 -and $p.ProcessName -ne [System.IO.Path]::GetFileNameWithoutExtension($Exe)) {
            if (-not $bg.ContainsKey($p.ProcessName)) { $bg[$p.ProcessName] = 0.0 }
            $bg[$p.ProcessName] += $d
        }
    }
}
$tot = 0.0
foreach ($k in $bg.Keys) { $tot += $bg[$k] }
Write-Host ("[bench_wrap] exit={0} wall_s={1:N1} bg_cpu_s={2:N1} avg_bg_cores={3:N2}" -f $code, $wall, $tot, ($tot / [math]::Max(0.01, $wall)))
$bg.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 5 | ForEach-Object {
    Write-Host ("  bg {0}: {1:N1} CPU-s" -f $_.Key, $_.Value)
}
exit $code
