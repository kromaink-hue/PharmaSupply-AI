# Clé chiffrée par Windows DPAPI pour le compte courant ; aucun secret dans le code.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$secretDirectory = Join-Path $projectRoot 'data\metadata'
$secretPath = Join-Path $secretDirectory 'geodair_api_key.dpapi'
$secureKey = Read-Host 'Clé API Geodair' -AsSecureString
if ($secureKey.Length -eq 0) { throw 'Clé vide : configuration annulée.' }
New-Item -ItemType Directory -Force -Path $secretDirectory | Out-Null
$secureKey | ConvertFrom-SecureString | Set-Content -LiteralPath $secretPath -Encoding ASCII
Write-Host 'Clé enregistrée sous protection Windows pour ce compte utilisateur.'
