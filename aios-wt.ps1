$ErrorActionPreference = "Stop"
$Launcher = Join-Path $PSScriptRoot "aios.ps1"

$ForwardArgs = New-Object 'System.Collections.Generic.List[string]'
$TargetVmid = "252"
$HasExplicitVmid = $false

foreach ($arg in $args) {
    if ($arg -in @("--250", "-250", "/250")) {
        $TargetVmid = "250"
        continue
    }
    if ($arg -in @("--252", "-252", "/252")) {
        $TargetVmid = "252"
        continue
    }
    if ($arg -eq "--vmid" -or $arg -like "--vmid=*") {
        $HasExplicitVmid = $true
    }
    [void]$ForwardArgs.Add([string]$arg)
}

if (-not $HasExplicitVmid) {
    $ForwardArgs.Insert(0, "--vmid")
    $ForwardArgs.Insert(1, $TargetVmid)
}

$WtCmd = Get-Command "wt.exe" -ErrorAction SilentlyContinue
$PwshCmd = Get-Command "pwsh" -ErrorAction SilentlyContinue
$ShellBin = if ($PwshCmd) { $PwshCmd.Source } else { "powershell.exe" }
[string[]]$ForwardArray = $ForwardArgs.ToArray()
[string[]]$WtArgs = @(
    "-p", "AIOS CLI",
    $ShellBin, "-NoLogo", "-NoExit", "-ExecutionPolicy", "Bypass", "-File", $Launcher
) + $ForwardArray

if ($env:AIOS_WT_DRY_RUN -eq "1") {
    [ordered]@{
        wt       = if ($WtCmd) { $WtCmd.Source } else { $null }
        shell    = $ShellBin
        launcher = $Launcher
        args     = $ForwardArray
        wt_args  = $WtArgs
    } | ConvertTo-Json -Compress
    exit 0
}

if ($WtCmd) {
    & $WtCmd.Source @WtArgs
    exit $LASTEXITCODE
}
else {
    Write-Warning "wt.exe nebyl nalezen; spouštím přímo v aktuální konzoli."
    & $Launcher @ForwardArray
    exit $LASTEXITCODE
}
