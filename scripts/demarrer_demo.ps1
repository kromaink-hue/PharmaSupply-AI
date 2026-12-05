param([switch]$NouveauTunnel)
$ErrorActionPreference = 'Stop'
$projet = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projet
$dockerDemo = (Get-Command docker -ErrorAction SilentlyContinue).Source
if (-not $dockerDemo) { $dockerDemo = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin\docker.exe' }
& $dockerDemo info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Démarrer Docker Desktop puis relancer ce script.' }
$env:HF_CACHE_DIR = Join-Path $env:USERPROFILE '.cache\huggingface'
$env:PHARMASUPPLY_API_PORT = '8005'
$env:PHARMASUPPLY_UI_PORT = '8505'
& $dockerDemo compose -p pharmasupply-validation25 up -d --no-build
if ($LASTEXITCODE -ne 0) { throw 'Échec du démarrage Docker.' }
$etatDemo = Join-Path $projet 'tmp\demo'
New-Item -ItemType Directory -Force -Path $etatDemo | Out-Null
$cloudDemo = Join-Path $projet 'tools\cloudflared.exe'
if (-not (Test-Path -LiteralPath $cloudDemo)) { throw 'cloudflared.exe absent de tools/ (distribution officielle Cloudflare requise).' }
$pidDemo = Join-Path $etatDemo 'tunnel.pid'
$logDemo = Join-Path $etatDemo 'tunnel.log'
$actifDemo = $null
if (Test-Path -LiteralPath $pidDemo) {
    $actifDemo = Get-Process -Id ([int](Get-Content -LiteralPath $pidDemo)) -ErrorAction SilentlyContinue
    if ($actifDemo -and $actifDemo.Path -ne $cloudDemo) { throw 'Le PID enregistré appartient à un autre programme.' }
}
if ($actifDemo -and $NouveauTunnel) { Stop-Process -Id $actifDemo.Id; $actifDemo = $null }
if (-not $actifDemo) {
    $processDemo = Start-Process -FilePath $cloudDemo -ArgumentList @('tunnel','--url','http://127.0.0.1:8005','--no-autoupdate','--protocol','http2') -WindowStyle Hidden -RedirectStandardError $logDemo -RedirectStandardOutput (Join-Path $etatDemo 'tunnel.stdout.log') -PassThru
    $processDemo.Id | Set-Content -LiteralPath $pidDemo
}
$urlDemo = $null
for ($iDemo = 0; $iDemo -lt 45; $iDemo++) {
    if (Test-Path -LiteralPath $logDemo) {
        $matchDemo = [regex]::Match((Get-Content -LiteralPath $logDemo -Raw), 'https://[a-z0-9-]+\.trycloudflare\.com')
        if ($matchDemo.Success) { $urlDemo = $matchDemo.Value; break }
    }
    Start-Sleep -Seconds 1
}
if (-not $urlDemo) { throw 'URL du tunnel absente ; consulter tmp/demo/tunnel.log.' }
$urlDemo | Set-Content -LiteralPath (Join-Path $etatDemo 'api_url.txt')
$santeDemo = Invoke-RestMethod -Uri ($urlDemo + '/health') -TimeoutSec 30
if ($santeDemo.statut -ne 'ok') { throw 'Santé HTTPS non validée.' }
Write-Host "API HTTPS vérifiée : $urlDemo"
Write-Host 'Interface locale : http://127.0.0.1:8505'
Write-Host 'Si le tunnel a changé, actualiser PHARMASUPPLY_API_URL dans les secrets Streamlit.'
