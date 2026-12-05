$ErrorActionPreference = "Stop"
$projetApp = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$nomVeille = "PharmaSentinel-Veille-Quotidienne"
$destinationEtat = Join-Path $projetApp "data\metadata\application24_planification.json"
try {
    $existante = Get-ScheduledTask -TaskName $nomVeille -ErrorAction SilentlyContinue
    if ($existante) {
        $declencheurVeille = New-ScheduledTaskTrigger -Daily -At "07:30"
        Set-ScheduledTask -TaskName $nomVeille -Trigger $declencheurVeille | Out-Null
    } else {
        & (Join-Path $projetApp "scripts\planifier_pharmasentinel.ps1") -Heure "07:30" -Nom $nomVeille | Out-Null
    }
    $tacheVeille = Get-ScheduledTask -TaskName $nomVeille
    $etatVeille = @{ statut = "active à 7 h 30"; nom = $nomVeille; heure = "07:30";
        fuseau = [TimeZoneInfo]::Local.Id; action = $tacheVeille.Actions.Execute;
        prochaine_execution = (Get-ScheduledTaskInfo -TaskName $nomVeille).NextRunTime.ToString("o") }
    $etatVeille | ConvertTo-Json | Set-Content -LiteralPath $destinationEtat -Encoding UTF8
    $etatVeille | ConvertTo-Json
} catch {
    @{ statut = "installation Windows non aboutie"; erreur = $_.Exception.Message;
       repli = "Déclenchement à l'ouverture et à 7 h 30 tant que l'application reste ouverte." } |
        ConvertTo-Json | Set-Content -LiteralPath $destinationEtat -Encoding UTF8
    throw
}
