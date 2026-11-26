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
    & $VenvCli @CliArgs
    exit $LASTEXITCODE
}
elseif (Test-Path $VenvPy) {
    & $VenvPy -m aios_cli @CliArgs
    exit $LASTEXITCODE
}
else {
    Write-Error "aios-cli virtualenv nebyl nalezen v '$PSScriptRoot\cli\.venv'."
    exit 1
}
