param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "aios.ps1") --vmid 252 @CliArgs
exit $LASTEXITCODE
