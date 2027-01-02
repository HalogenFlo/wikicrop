param()
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$complete = Join-Path $root 'data/runs/slm_sft_v711/COMPLETE.json'
if (-not (Test-Path -LiteralPath $complete -PathType Leaf)) {
    throw "Required dataset marker is missing: $complete"
}
$python = Join-Path $root '.venv-slm/Scripts/python.exe'
$jobctl = Join-Path $root 'scripts/jobctl_v711.py'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Training Python not found: $python" }
if (-not (Test-Path -LiteralPath $jobctl -PathType Leaf)) { throw "Supervisor script not found: $jobctl" }
$runDir = Join-Path $root 'models/runs/qwen3-1.7b-nothink-v711'
New-Item -ItemType Directory -Path $runDir -Force | Out-Null
$pidFile = Join-Path $runDir 'supervisor_pid.txt'
if (Test-Path -LiteralPath $pidFile -PathType Leaf) {
    $rawPid = ([System.IO.File]::ReadAllText($pidFile)).Trim()
    $existingPid = 0
    if ([int]::TryParse($rawPid, [ref]$existingPid) -and $existingPid -gt 0) {
        $existingProc = Get-Process -Id $existingPid -ErrorAction SilentlyContinue
        if ($null -ne $existingProc) {
            throw "Supervisor is already running with ProcessId=$existingPid ($($existingProc.ProcessName)); refusing to spawn duplicate training."
        }
    }
}
$commandLine = '"' + $python + '" -u "' + $jobctl + '" supervise'
$startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $commandLine
    CurrentDirectory = $root
    ProcessStartupInformation = $startup
}
if ($result.ReturnValue -ne 0) { throw "WMI process creation failed with return code $($result.ReturnValue)" }
[System.IO.File]::WriteAllText($pidFile, [string]$result.ProcessId, [System.Text.UTF8Encoding]::new($false))
Write-Output "Supervisor ProcessId=$($result.ProcessId)"
