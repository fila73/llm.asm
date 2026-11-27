param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$VenvCli = Join-Path $PSScriptRoot "cli\.venv\Scripts\aios-cli.exe"
$VenvPy = Join-Path $PSScriptRoot "cli\.venv\Scripts\python.exe"

if (Test-Path $VenvCli) {
    if ($CliArgs -and $CliArgs.Count -gt 0) {
        & $VenvCli @CliArgs
    } else {
        & $VenvCli
    }
    exit $LASTEXITCODE
}
elseif (Test-Path $VenvPy) {
    if ($CliArgs -and $CliArgs.Count -gt 0) {
        & $VenvPy -m aios_cli @CliArgs
    } else {
        & $VenvPy -m aios_cli
    }
    exit $LASTEXITCODE
}
else {
    Write-Error "aios-cli virtualenv nebyl nalezen v '$PSScriptRoot\cli\.venv'."
    exit 1
}
