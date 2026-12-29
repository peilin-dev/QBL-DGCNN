# Use the Python interpreter of the active environment.
$ErrorActionPreference = "Stop"
& python (Join-Path $PSScriptRoot "reproduce.py") prepare @args
exit $LASTEXITCODE
