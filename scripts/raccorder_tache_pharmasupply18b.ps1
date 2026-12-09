param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$Run
)
$ErrorActionPreference='Stop'
$projectRoot=(Resolve-Path -LiteralPath $Root).Path
$runFolder=(Resolve-Path -LiteralPath $Run).Path
$taskName='PharmaSupply-Collecte-Meteo-Pollen-V1'
$task=Get-ScheduledTask -TaskName $taskName
if ((Get-TimeZone).Id -ne 'Romance Standard Time') { throw 'Le fuseau Windows doit rester Paris.' }
$oldBoundary=@($task.Triggers | ForEach-Object {$_.StartBoundary})
if ($oldBoundary.Count -ne 1 -or $oldBoundary[0] -notmatch 'T09:00:00') { throw 'Cadence existante differente de 09:00 ; aucune modification.' }
$python=Join-Path $projectRoot '.venv-pharmademand\Scripts\python.exe'
$script=Join-Path $PSScriptRoot 'actualiser_meteo_pollen.py'
$arguments='"'+$script+'" --root "'+$projectRoot+'" --pharmasupply-run "'+$runFolder+'"'
$backup=Join-Path $runFolder 'automation/planification_avant_pharmasupply18b.xml'
if (!(Test-Path -LiteralPath $backup)) { Export-ScheduledTask -TaskName $taskName | Set-Content -LiteralPath $backup -Encoding UTF8 }
if ($task.Actions.Execute -ne $python -or $task.Actions.Arguments -ne $arguments) {
    if ($task.Actions.Arguments -notmatch 'actualiser_meteo_pollen.py') { throw 'Action non reconnue : aucune modification.' }
    $action=New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $projectRoot
    Set-ScheduledTask -TaskName $taskName -Action $action | Out-Null
}
$verified=Get-ScheduledTask -TaskName $taskName
if ($verified.Triggers.StartBoundary -ne $oldBoundary[0]) { throw 'Le declencheur a change de maniere inattendue.' }
$info=Get-ScheduledTaskInfo -TaskName $taskName
$receipt=@{task_name=$taskName;heure='09:00';timezone='Europe/Paris';next_run=$info.NextRunTime.ToString('o');start_when_available=$verified.Settings.StartWhenAvailable;nouvelle_tache=$false;conditions='PC allume et session ouverte, rattrapage au retour'}
$receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runFolder 'automation/planification.json') -Encoding UTF8
$receipt | ConvertTo-Json
