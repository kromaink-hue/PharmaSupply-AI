param(
    [string]$Heure = "07:30",
    [string]$Nom = "PharmaSentinel-Veille-Quotidienne"
)
$ErrorActionPreference = "Stop"
$projet = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonVeille = Join-Path $projet ".venv-rag\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonVeille)) { throw "Environnement .venv-rag absent" }
if (Get-ScheduledTask -TaskName $Nom -ErrorAction SilentlyContinue) {
    throw "Une tâche porte déjà ce nom. Elle est conservée : $Nom"
}
$arguments = '-m pharmasupply.pharmasentinel.veille --root "' + $projet + '"'
$action = New-ScheduledTaskAction -Execute $pythonVeille -Argument $arguments -WorkingDirectory $projet
$trigger = New-ScheduledTaskTrigger -Daily -At $Heure
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
# Contexte utilisateur connecté, sans mot de passe ni élévation.
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $Nom -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description "Publications ANSM, SPF et Sentinelles ; corpus et RAG incrémentaux."
