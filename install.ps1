param(
    [Parameter(Mandatory = $true, HelpMessage = "A local model path, a repository id, or owner/name:file.gguf")]
    [string]$Model
)

# Barracuda AI Systems Accelerator - unattended Windows installer.
# Copyright (c) 2026 Tico Internet LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
#
# This script takes exactly one parameter and asks nothing. Everything else is
# internal: the install directory, the models directory and the log are
# environment variables, never parameters.

$ErrorActionPreference = 'Stop'

function Write-Log {
    param([string]$Message)
    $stamp = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK')
    $line = "$stamp $Message"
    Write-Output $line
    if ($script:LogPath) {
        Add-Content -Path $script:LogPath -Value $line -Encoding utf8
    }
}

function Fail {
    param([string]$Message, [int]$Code = 1)
    Write-Log "FAILED: $Message"
    Write-Output ""
    Write-Output "The installation did not complete."
    Write-Output $Message
    exit $Code
}

# 1. Platform and PowerShell version.
if (-not ($IsWindows -or $env:OS -eq 'Windows_NT')) {
    Fail "This installer runs on Windows only." 2
}
if ($PSVersionTable.PSVersion.Major -lt 5 -or
    ($PSVersionTable.PSVersion.Major -eq 5 -and $PSVersionTable.PSVersion.Minor -lt 1)) {
    Fail "PowerShell 5.1 or newer is required; this is $($PSVersionTable.PSVersion)." 2
}

# 2. The repository root is the script's own directory.
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Test-Path (Join-Path $RepoRoot 'Cargo.toml'))) {
    Fail "No Cargo.toml next to install.ps1; run the installer from the repository." 2
}

# The log lives beside the per-user data of the product.
$DataRoot = Join-Path $env:LOCALAPPDATA 'Barracuda'
if (-not (Test-Path $DataRoot)) { New-Item -ItemType Directory -Path $DataRoot -Force | Out-Null }
$script:LogPath = Join-Path $DataRoot 'install.log'
Write-Log "installing Barracuda AI Systems Accelerator"
Write-Log "repository: $RepoRoot"
Write-Log "model     : $Model"

# The install directory, overridable with BARRACUDA_HOME.
if ($env:BARRACUDA_HOME -and $env:BARRACUDA_HOME.Trim().Length -gt 0) {
    $InstallDir = $env:BARRACUDA_HOME
} else {
    $InstallDir = Join-Path $env:LOCALAPPDATA 'Programs\Barracuda'
}

# The models directory is only forced when the operator names one. Otherwise the
# product keeps its own default, so a model that is already on the machine is
# found and never downloaded a second time.
$ModelsDir = $null
if ($env:BARRACUDA_MODELS_DIR -and $env:BARRACUDA_MODELS_DIR.Trim().Length -gt 0) {
    $ModelsDir = $env:BARRACUDA_MODELS_DIR
}

# 3. cargo on PATH and the MSVC toolchain.
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargo) {
    Fail "cargo is not on PATH. Install Rust from https://rustup.rs and run this installer again." 3
}
$rustc = Get-Command rustc -ErrorAction SilentlyContinue
$hostTriple = ''
if ($rustc) {
    $version = & rustc -vV 2>&1 | Out-String
    if ($version -match 'host:\s*(\S+)') { $hostTriple = $Matches[1] }
}
if ($hostTriple -ne 'x86_64-pc-windows-msvc') {
    Fail ("The toolchain resolves to '$hostTriple', not x86_64-pc-windows-msvc. " +
          "rust-toolchain.toml pins the channel; install it with: " +
          "rustup toolchain install stable-x86_64-pc-windows-msvc") 3
}
Write-Log "toolchain : $hostTriple"

# 4. Build the release binary.
Write-Log "building  : cargo build --release --locked -p barracuda"
$buildOutput = & cargo build --release --locked -p barracuda 2>&1 | Out-String
$buildCode = $LASTEXITCODE
$buildOutput -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 } |
    ForEach-Object { Add-Content -Path $script:LogPath -Value "  $_" -Encoding utf8 }
if ($buildCode -ne 0) {
    Write-Output "The build failed. The last lines of its output:"
    $buildOutput -split "`r?`n" | Select-Object -Last 25 | ForEach-Object { Write-Output "  $_" }
    Fail "cargo build --release --locked -p barracuda exited with $buildCode. The full output is in $script:LogPath." 4
}

$Built = Join-Path $RepoRoot 'target\release\barracuda.exe'
if (-not (Test-Path $Built)) {
    Fail "The build reported success but $Built does not exist." 4
}

# 5. Install the binary.
if (-not (Test-Path $InstallDir)) { New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null }
$Installed = Join-Path $InstallDir 'barracuda.exe'
Copy-Item -Path $Built -Destination $Installed -Force
Write-Log "installed : $Installed"

# 6. Resolve and, only when it is missing, download the model.
$fetchArgs = @('fetch', '--model', $Model)
if ($ModelsDir) { $fetchArgs += @('--models-dir', $ModelsDir) }
Write-Log "model     : barracuda.exe $($fetchArgs -join ' ')"
$modelPath = & $Installed @fetchArgs 2>&1 | Out-String
$fetchCode = $LASTEXITCODE
$modelPath -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 } |
    ForEach-Object { Add-Content -Path $script:LogPath -Value "  $_" -Encoding utf8 }
if ($fetchCode -ne 0) {
    Write-Output $modelPath
    Fail "The model could not be resolved or transferred (exit $fetchCode)." 5
}
$ModelFile = ($modelPath -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 } | Select-Object -Last 1).Trim()
Write-Log "model path: $ModelFile"

# 7. The hardware probe.
$probe = & $Installed probe 2>&1 | Out-String
$probeCode = $LASTEXITCODE
Add-Content -Path $script:LogPath -Value "probe: $probe" -Encoding utf8
if ($probeCode -ne 0) {
    Fail "The hardware probe failed (exit $probeCode)." 6
}
Write-Log "probe     : $($probe.Trim())"

# 8. The legal lines. A placeholder does not fail the installation; it blocks
#    the release, and the summary says so.
$legal = & $Installed legal-check 2>&1 | Out-String
$legalCode = $LASTEXITCODE
Add-Content -Path $script:LogPath -Value "legal-check (exit $legalCode): $legal" -Encoding utf8

# 9. The launcher.
$Launcher = Join-Path $InstallDir 'barracuda.cmd'
@"
@echo off
"$Installed" %*
"@ | Set-Content -Path $Launcher -Encoding ascii
Write-Log "launcher  : $Launcher"

# 10. The Start-menu shortcut, when the shell offers one. A failure here is
#     logged and ignored: the shortcut is a convenience, not a step.
try {
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Programs')) 'Barracuda.lnk'))
    $shortcut.TargetPath = $Installed
    $shortcut.WorkingDirectory = $InstallDir
    $shortcut.Save()
    Write-Log "shortcut  : created"
} catch {
    Write-Log "shortcut  : not created ($($_.Exception.Message))"
}

# 11. The summary.
Write-Output ""
Write-Output "Barracuda AI Systems Accelerator is installed."
Write-Output ""
Write-Output "  installed : $Installed"
Write-Output "  launcher  : $Launcher"
Write-Output "  model     : $ModelFile"
Write-Output "  probe     : $($probe.Trim())"
Write-Output "  log       : $script:LogPath"
Write-Output ""
Write-Output "The legal lines in this build:"
$legal -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 } | ForEach-Object { Write-Output "  $_" }
Write-Output ""
if ($legalCode -ne 0) {
    Write-Output "RELEASE GATE: not passed. A legal line is still a placeholder, as printed above."
    Write-Output "The installation succeeded; a release may not be packaged until the owner supplies the text."
} else {
    Write-Output "RELEASE GATE: passed."
}
Write-Output ""
Write-Output "Start it with: $Launcher"
exit 0
