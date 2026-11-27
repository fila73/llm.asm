param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$CliDir = Join-Path $PSScriptRoot "cli"
$VenvDir = Join-Path $CliDir ".venv"
$VenvCli = Join-Path $VenvDir "Scripts\aios-cli.exe"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

function Find-Python311 {
    $Candidates = @(
        @{ Exe = "py"; Prefix = @("-3") },
        @{ Exe = "python"; Prefix = @() },
        @{ Exe = "python3"; Prefix = @() }
    )
    $PrevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($Cand in $Candidates) {
            $Cmd = Get-Command $Cand.Exe -ErrorAction SilentlyContinue
            if (-not $Cmd) {
                continue
            }
            $Prefix = $Cand.Prefix
            & $Cmd.Source @Prefix -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $Cmd.Source; Prefix = $Prefix }
            }
        }
    }
    finally {
        $ErrorActionPreference = $PrevPref
    }
    return $null
}

function Test-ObelMonoInstalled {
    $LocalFonts = Join-Path $env:LOCALAPPDATA "Microsoft\Windows\Fonts"
    foreach ($Dir in @($LocalFonts, "C:\Windows\Fonts")) {
        if ($Dir -and (Test-Path $Dir)) {
            $Hit = Get-ChildItem -Path $Dir -Filter "ObelMono*.ttf" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($Hit) {
                return $true
            }
        }
    }
    return $false
}

if (-not ((Test-Path $VenvCli) -or (Test-Path $VenvPy))) {
    Write-Host "[aios] První spuštění: připravuji Python virtualenv v '$VenvDir'..." -ForegroundColor Cyan
    $PyInfo = Find-Python311
    if (-not $PyInfo) {
        Write-Error "Nebyl nalezen Python >= 3.11 (zkontroluj 'py -3' nebo 'python' v PATH). Nainstaluj Python 3.11+ a spusť znovu."
        exit 1
    }

    $PyExe = $PyInfo.Exe
    $PyPrefix = $PyInfo.Prefix
    & $PyExe @PyPrefix -m venv $VenvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
        Write-Error "Vytvoření virtualenvu v '$VenvDir' selhalo (exit $LASTEXITCODE)."
        exit 1
    }

    Write-Host "[aios] Instaluji balíček 'aios-cli'..." -ForegroundColor Cyan
    & $VenvPy -m pip install --disable-pip-version-check -e $CliDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Instalace 'aios-cli' do '$VenvDir' selhala (exit $LASTEXITCODE)."
        exit 1
    }

    if ((-not (Test-ObelMonoInstalled)) -and ($env:AIOS_SKIP_FONT_SETUP -ne "1")) {
        Write-Host "[aios] Instaluji font Obel Mono a profil Windows Terminálu..." -ForegroundColor Cyan
        try {
            & $VenvPy -m aios_cli.font_setup | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "Instalace fontu Obel Mono skončila s kódem $LASTEXITCODE; pokračuji s výchozím fontem."
            }
        }
        catch {
            Write-Warning "Nepodařilo se nainstalovat font Obel Mono ($_); pokračuji s výchozím fontem."
        }
    }
}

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
    Write-Error "aios-cli virtualenv nebyl nalezen v '$VenvDir'."
    exit 1
}
