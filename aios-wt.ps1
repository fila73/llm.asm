param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
$Launcher = Join-Path $PSScriptRoot "aios.ps1"

$WtCmd = Get-Command "wt.exe" -ErrorAction SilentlyContinue
if ($WtCmd) {
    $WtArgs = @("-p", "AIOS CLI", "pwsh", "-NoLogo", "-NoExit", "-File", $Launcher)
    if ($CliArgs -and $CliArgs.Count -gt 0) {
        $WtArgs += $CliArgs
    }
    Start-Process -FilePath $WtCmd.Source -ArgumentList $WtArgs -ErrorAction Stop
}
else {
    Write-Warning "wt.exe nebyl nalezen; spouštím přímo v aktuální konzoli."
    & $Launcher @CliArgs
    exit $LASTEXITCODE
}
