<#
.SYNOPSIS
  Build StrategyTestMockUp into dist\stm\ (the folder the user runs and Claude Desktop's MCP config points at).

.DESCRIPTION
  Default: 1. venv + deps, 2. pytest (-SkipTests), 3. refuse if dist\stm\ is in use, 4. stash user data
  (market_data, db, exports, stm.toml), 5. PyInstaller (scripts\stm.spec): stm.exe (console: CLI + MCP) and
  StrategyTestMockUp.exe (windowed: app + tray) sharing _internal\, 6. restore user data, 7. fill dist\stm
  (stm.toml if missing, docs, empty folders), 8. stm init (example strategies), 9. smoke test.
  User data already in dist\stm survives every rebuild.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build.ps1
#>
param(
    [string]$Python = "py -3.12",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Invoke-Step([string]$Name, [scriptblock]$Body) {
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Body
    if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) { throw "$Name failed (exit $LASTEXITCODE)" }
}

$Venv = Join-Path $Root ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$DistApp = Join-Path $Root "dist\stm"
$Stash = Join-Path $Root "_dist_user_data"
$UserItems = @("market_data", "db", "exports", "stm.toml")
$DataDirs = @("db\markets", "db\runs", "db\strategies", "db\risk_profiles", "db\presets",
              "exports\market", "exports\strategy", "exports\runs", "market_data")

if (Test-Path $Stash) {
    throw "$Stash is left over from an interrupted build: move its items back into $DistApp, delete it, then rerun"
}

if (-not (Test-Path $Py)) {
    Invoke-Step "create venv" { Invoke-Expression "$Python -m venv `"$Venv`"" }
}
Invoke-Step "install project + dev + ui deps" { & $Py -m pip install --disable-pip-version-check -q -e ".[dev,ui]" }

# tests run before user data moves: tests/test_cleanup.py reads dist\stm\db
if (-not $SkipTests) {
    $pyArgs = @("-m", "pytest")
    if (-not (Test-Path (Join-Path $DistApp "db\strategies\rsi_pullback\strategy.yaml"))) {
        Write-Warning "dist\stm\db has no rsi_pullback yet: deselecting its 2 dist tests"
        $pyArgs += "--deselect=tests/test_cleanup.py::test_dist_rsi_pullback_yaml_has_no_regime_and_loads"
    }
    Invoke-Step "pytest" { & $Py @pyArgs }
}

# refuse while the app or its MCP server runs from dist\stm (PyInstaller would fail halfway on locked files)
$busy = @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath -like "$DistApp\*" })
if ($busy.Count) {
    $busy | ForEach-Object { Write-Host "  PID $($_.ProcessId)  $($_.CommandLine)" -ForegroundColor Yellow }
    throw "processes run from $DistApp : close the app / disconnect the stm server in Claude Desktop, then rerun"
}

New-Item -ItemType Directory -Force $Stash | Out-Null
foreach ($d in $UserItems) {
    if (Test-Path (Join-Path $DistApp $d)) { Move-Item (Join-Path $DistApp $d) (Join-Path $Stash $d) }
}
try {
    Invoke-Step "pyinstaller" {
        & $Py -m PyInstaller --noconfirm --clean --distpath dist --workpath build scripts\stm.spec
    }
} finally {
    New-Item -ItemType Directory -Force $DistApp | Out-Null
    foreach ($d in $UserItems) {
        $saved = Join-Path $Stash $d
        if (Test-Path $saved) {
            $target = Join-Path $DistApp $d
            if (Test-Path $target) { Remove-Item -Recurse -Force $target }   # fresh copy from the build; the user's wins
            Move-Item $saved $target
        }
    }
    if (Get-ChildItem $Stash) { throw "could not move everything back from $Stash into $DistApp; do it by hand" }
    Remove-Item $Stash
}

Invoke-Step "fill $DistApp" {
    $toml = Join-Path $DistApp "stm.toml"
    if (-not (Test-Path $toml)) { Copy-Item -Force "src\stm\defaults\stm.toml" $toml }
    $distDocs = Join-Path $DistApp "docs"
    if (Test-Path $distDocs) { Remove-Item -Recurse -Force $distDocs }   # drops internal docs an older build left
    New-Item -ItemType Directory -Force $distDocs | Out-Null
    foreach ($d in "calibration", "screenshots", "stm-bundle.schema.json") {
        if (Test-Path (Join-Path "docs" $d)) { Copy-Item -Recurse -Force (Join-Path "docs" $d) $distDocs }   # screenshots exist only after documentarist runs
    }
    foreach ($d in $DataDirs) {
        New-Item -ItemType Directory -Force (Join-Path $DistApp $d) | Out-Null   # no-op where it exists
    }
    $global:LASTEXITCODE = 0
}

# stm init installs the examples only while db\strategies has no user strategy, and keeps an existing stm.toml
Invoke-Step "example strategies" {
    $env:STM_HOME = $null
    & (Join-Path $DistApp "stm.exe") init --home $DistApp | Out-Null
}

# smoke.py works in throwaway homes; it only reads the given folder
Invoke-Step "smoke test" {
    $env:STM_HOME = $null
    & $Py scripts\smoke.py $DistApp
}

Write-Host "Built $DistApp\stm.exe" -ForegroundColor Green

