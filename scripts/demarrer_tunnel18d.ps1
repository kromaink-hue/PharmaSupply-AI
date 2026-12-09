param(
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [string]$RunDirectory,
    [switch]$InstallerDemarrage
)
$ErrorActionPreference = 'Stop'
$code18d = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$data18d = (Resolve-Path -LiteralPath $DataRoot).Path
if (-not $RunDirectory) { $RunDirectory = Join-Path $data18d 'reports\pharmasupply18b\validation_locale_v1' }
$run18d = (Resolve-Path -LiteralPath $RunDirectory).Path
$python18d = Join-Path $data18d '.venv-pharmademand\Scripts\python.exe'
$pythonw18d = Join-Path $data18d '.venv-pharmademand\Scripts\pythonw.exe'
$worker18d = Join-Path $code18d 'scripts\tunnel_cloudflare18d.py'
$folder18d = Join-Path $run18d 'tunnel18d'
New-Item -ItemType Directory -Force -Path $folder18d | Out-Null
if (-not (Test-Path -LiteralPath $python18d)) { throw 'Environnement V1 existant absent.' }
$arguments18d = '"{0}" supervise --root "{1}" --run "{2}"' -f $worker18d,$data18d,$run18d

if ($InstallerDemarrage) {
    if (-not (Test-Path -LiteralPath $pythonw18d)) { throw 'pythonw.exe requis pour le lancement sans fenêtre.' }
    $user18d = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action18d = New-ScheduledTaskAction -Execute $pythonw18d -Argument $arguments18d -WorkingDirectory $code18d
    $trigger18d = New-ScheduledTaskTrigger -AtLogOn -User $user18d
    $settings18d = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero)
    $principal18d = New-ScheduledTaskPrincipal -UserId $user18d -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName 'PharmaSupply-Tunnel-FastAPI-18d' -Action $action18d `
        -Trigger $trigger18d -Settings $settings18d -Principal $principal18d `
        -Description 'Quick Tunnel FastAPI 8018 ; aucun secret dans les arguments.' -Force | Out-Null
    Write-Host 'Demarrage du tunnel prevu a ouverture de session Windows ; Docker doit etre disponible.'
}

# Réutiliser le superviseur actif : un redémarrage inutile changerait le nom HTTPS.
$active18d = $false
$status18d = Join-Path $folder18d 'status.json'
if (Test-Path -LiteralPath $status18d) {
    $state18d = Get-Content -LiteralPath $status18d -Raw | ConvertFrom-Json
    if ($state18d.worker_pid) {
        $process18d = Get-CimInstance Win32_Process -Filter "ProcessId = $($state18d.worker_pid)"
        $active18d = $process18d -and $process18d.CommandLine.Replace('\','/').Contains($worker18d.Replace('\','/'))
    }
}
if (-not $active18d) {
    Start-Process -FilePath $python18d -ArgumentList $arguments18d -WorkingDirectory $code18d `
        -WindowStyle Hidden -RedirectStandardOutput (Join-Path $folder18d 'worker.stdout.log') `
        -RedirectStandardError (Join-Path $folder18d 'worker.stderr.log') | Out-Null
    Write-Host 'Superviseur du tunnel lance en arriere-plan.'
} else { Write-Host 'Tunnel existant conserve ; aucune rotation de son URL.' }
Write-Host ('Etat local : '+$status18d)
Write-Host ('Lignes a copier dans Streamlit Secrets : '+(Join-Path $folder18d 'streamlit_secrets.toml'))
