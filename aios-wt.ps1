param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
$Launcher = Join-Path $PSScriptRoot "aios.ps1"

$WtCmd = Get-Command "wt.exe" -ErrorAction SilentlyContinue
if ($WtCmd) {
    $PwshCmd = Get-Command "pwsh" -ErrorAction SilentlyContinue
    $ShellBin = if ($PwshCmd) { $PwshCmd.Source } else { "powershell.exe" }
    $WtArgs = @("-p", "AIOS CLI", $ShellBin, "-NoLogo", "-NoExit", "-File", $Launcher)
    if ($CliArgs -and $CliArgs.Count -gt 0) {
        $WtArgs += $CliArgs
    }
    Start-Process -FilePath $WtCmd.Source -ArgumentList $WtArgs -ErrorAction Stop
}
else {
    Write-Warning "wt.exe nebyl nalezen; spouštím přímo v aktuální konzoli."
    if ($CliArgs -and $CliArgs.Count -gt 0) {
        & $Launcher @CliArgs
    } else {
        & $Launcher
    }
    exit $LASTEXITCODE
}
