param(
    [ValidateSet('smoke', 'train-check', 'train', 'evaluate', 'scripted', 'scenario')]
    [string]$Mode = 'smoke',

    [string]$Layout = '',
    [int]$Seed = 42,
    [switch]$DryRun,
    [switch]$CudaGraphs,
    [switch]$GruUnroll,
    [switch]$Untrained,
    [switch]$NoUpload,
    [string]$Run = '',
    [string]$PartnerRun = '',
    [int]$Episodes = 5,
    [int]$EvalSeed = 1000,
    [string]$WslDistribution = ''
)

$ErrorActionPreference = 'Stop'
# Optional local settings can select a distribution; otherwise use WSL's default.
$localSettings = Join-Path (Split-Path $PSScriptRoot -Parent) '.local/overcooked.ps1'
if (Test-Path -LiteralPath $localSettings) {
    . $localSettings
}
$wslOptions = @()
if ($WslDistribution) {
    $wslOptions = @('-d', $WslDistribution)
}
$runArguments = @('./run.sh', $Mode)

if ($CudaGraphs -and $Mode -ne 'train') {
    throw '-CudaGraphs is available with train mode.'
}
if ($GruUnroll -and $Mode -ne 'train') {
    throw '-GruUnroll is available with train mode.'
}

if ($Mode -ne 'evaluate' -and ($Untrained -or $NoUpload -or $Run -or $PartnerRun -or $PSBoundParameters.ContainsKey('Episodes') -or $PSBoundParameters.ContainsKey('EvalSeed'))) {
    throw '-Untrained, -NoUpload, -Run, -PartnerRun, -Episodes and -EvalSeed are for evaluate mode.'
}

if ($Mode -eq 'train') {
    if ($Layout) {
        throw 'Training uses configs/coord_ring.yaml. Omit -Layout for this baseline.'
    }
    $runArguments += @('--seed', "$Seed")
    if ($CudaGraphs) {
        $runArguments += @('--config', 'configs/coord_ring_cuda_graphs.yaml')
    }
    if ($GruUnroll) {
        $runArguments += '--gru-unroll'
    }
    if ($DryRun) {
        $runArguments += '--dry-run'
    }
} elseif ($Mode -eq 'scripted') {
    if ($Layout -or $DryRun -or $PSBoundParameters.ContainsKey('Seed')) {
        throw 'Scripted replay uses original fixed starts. Omit -Layout, -DryRun and -Seed.'
    }
} elseif ($Mode -eq 'evaluate') {
    if ($Layout -or $DryRun) {
        throw 'Evaluation uses the baseline or saved training settings. Omit -Layout and -DryRun.'
    }
    if ([bool]$Untrained -eq [bool]$Run) {
        throw 'Choose exactly one: -Untrained or -Run <training-directory>.'
    }
    if ($PartnerRun -and -not $Run) {
        throw '-PartnerRun requires -Run; it cannot accompany -Untrained.'
    }
    if ($Untrained) {
        $runArguments += @('--untrained', '--seed', "$Seed")
    } else {
        if ($PSBoundParameters.ContainsKey('Seed')) {
            throw 'A saved policy uses its saved training seed. Omit -Seed.'
        }
        # Accept normal Windows paths, including spaces, from the caller's folder.
        $windowsRun = (Resolve-Path -LiteralPath $Run).Path
        $linuxRun = & wsl @wslOptions --exec wslpath -a -u $windowsRun
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not convert the saved run path for WSL.'
        }
        $runArguments += @('--run', "$linuxRun")
        if ($PartnerRun) {
            $windowsPartner = (Resolve-Path -LiteralPath $PartnerRun).Path
            $linuxPartner = & wsl @wslOptions --exec wslpath -a -u $windowsPartner
            if ($LASTEXITCODE -ne 0) {
                throw 'Could not convert the partner run path for WSL.'
            }
            $runArguments += @('--partner-run', "$linuxPartner")
        }
    }
    $runArguments += @('--episodes', "$Episodes", '--eval-seed', "$EvalSeed")
    if ($NoUpload) {
        $runArguments += '--no-upload'
    }
} else {
    if ($DryRun) {
        throw '-DryRun is available with train mode.'
    }
    if ($Layout) {
        $runArguments += @('--layout', $Layout)
    }
}

# Resolve the Linux working directory from this script, not the caller's folder.
& wsl @wslOptions --cd $PSScriptRoot --exec bash @runArguments
exit $LASTEXITCODE
