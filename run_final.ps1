# Run only after run_final_caches.ps1 finishes. Use the active environment.
$ErrorActionPreference = "Stop"
& python (Join-Path $PSScriptRoot "reproduce.py") train @args
exit $LASTEXITCODE
