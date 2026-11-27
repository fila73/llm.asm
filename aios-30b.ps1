param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
$ForwardArgs = @("--vmid", "252")
if ($CliArgs -and $CliArgs.Count -gt 0) {
    $ForwardArgs += $CliArgs
}
& (Join-Path $PSScriptRoot "aios.ps1") @ForwardArgs
exit $LASTEXITCODE
