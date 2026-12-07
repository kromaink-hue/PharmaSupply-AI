param(
    [Parameter(Mandatory=$true)][string]$Root,
    [string]$Heure = '09:00'
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath $Root).Path
$pythonPath = Join-Path $projectRoot '.venv-pharmademand\Scripts\python.exe'
$collectorPath = Join-Path $PSScriptRoot 'actualiser_meteo_pollen.py'
if (!(Test-Path -LiteralPath $pythonPath)) { throw 'Environnement Python Chronos existant introuvable.' }
if ((Get-TimeZone).Id -ne 'Romance Standard Time') { throw 'Le fuseau Windows doit etre Paris pour cette planification.' }
$taskName = 'PharmaSupply-Collecte-Meteo-Pollen-V1'
$arguments = '"' + $collectorPath + '" --root "' + $projectRoot + '"'
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) {
    if ($existing.Actions.Execute -eq $pythonPath -and $existing.Actions.Arguments -eq $arguments) {
        Write-Output 'Tache deja presente : aucune modification.'
        return
    }
    throw 'Une tache differente porte deja ce nom : aucune modification.'
}
$action = New-ScheduledTaskAction -Execute $pythonPath -Argument $arguments -WorkingDirectory $projectRoot
$startTime = [datetime]::ParseExact($Heure,'HH:mm',$null)
if ($startTime -le (Get-Date)) { $startTime = $startTime.AddDays(1) }
$trigger = New-ScheduledTaskTrigger -Daily -At $startTime
# Sans decalage fixe : le planificateur applique le fuseau Paris et ses changements d'heure.
$trigger.StartBoundary = $startTime.ToString("yyyy-MM-dd'T'HH:mm:ss")
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Collecte publique meteo, pollution et pollen V1, sans inference. PC allume et session ouverte ; rattrapage au retour.' | Select-Object TaskName,State
