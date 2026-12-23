param(
    [string]$OutputFile = "",
    [switch]$CubeclWgpu,
    [string]$ModelQ4_0 = "",
    [string]$ModelQ8_0 = "",
    [string]$LlamaBenchBin = "",
    [int]$PromptTokens = 128,
    [int]$GenTokens = 128,
    [int]$Threads = 0
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
if ([string]::IsNullOrWhiteSpace($OutputFile)) {
    $OutputFile = Join-Path $ScriptDir "comparison_summary.md"
}
if ($Threads -le 0) {
    $Threads = [Environment]::ProcessorCount
}
if ([string]::IsNullOrWhiteSpace($LlamaBenchBin)) {
    $cmd = Get-Command "llama-bench" -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $LlamaBenchBin = $cmd.Source
    }
}

$OutDir = Split-Path -Parent $OutputFile
if (-not [string]::IsNullOrWhiteSpace($OutDir) -and -not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}

$Header = @(
    "# ferrite-llm vs llama.cpp Benchmark Summary",
    "",
    "- Date (UTC): ``$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))``",
    "- OS: ``$([System.Environment]::OSVersion.VersionString)``",
    "- Threads: ``$Threads``",
    "- CubeCL wgpu enabled: ``$($CubeclWgpu.IsPresent)``",
    "",
    "## ferrite-bench (CPU Release)",
    ""
)
Set-Content -Path $OutputFile -Value $Header -Encoding UTF8

$Manifest = Join-Path $RepoRoot "Cargo.toml"
$FerriteBin = Join-Path $RepoRoot "target\release\ferrite-bench.exe"
if (Test-Path $FerriteBin) {
    & $FerriteBin | Add-Content -Path $OutputFile -Encoding UTF8
} else {
    & cargo run --release --manifest-path $Manifest -p ferrite-bench | Add-Content -Path $OutputFile -Encoding UTF8
}

if ($CubeclWgpu.IsPresent) {
    Add-Content -Path $OutputFile -Value @("", "## ferrite-bench (CubeCL wgpu)", "") -Encoding UTF8
    try {
        & cargo run --release --manifest-path $Manifest -p ferrite-bench --features cubecl-wgpu 2>&1 |
            Add-Content -Path $OutputFile -Encoding UTF8
    } catch {
        Add-Content -Path $OutputFile -Value "CubeCL wgpu run failed or unavailable on this host: $($_.Exception.Message)" -Encoding UTF8
    }
}

Add-Content -Path $OutputFile -Value @("", "## llama.cpp (llama-bench)", "") -Encoding UTF8

function Invoke-LlamaBench {
    param([string]$Label, [string]$ModelPath)
    Add-Content -Path $OutputFile -Value @("### $Label", "", '```text') -Encoding UTF8
    & $LlamaBenchBin -m $ModelPath -p $PromptTokens -n $GenTokens -t $Threads -o md 2>&1 |
        Add-Content -Path $OutputFile -Encoding UTF8
    Add-Content -Path $OutputFile -Value @('```', "") -Encoding UTF8
}

if ([string]::IsNullOrWhiteSpace($LlamaBenchBin) -or -not (Test-Path $LlamaBenchBin)) {
    Add-Content -Path $OutputFile -Value 'Skipped: `llama-bench` was not found on `PATH` (pass `-LlamaBenchBin` to override).' -Encoding UTF8
} elseif ([string]::IsNullOrWhiteSpace($ModelQ4_0) -and [string]::IsNullOrWhiteSpace($ModelQ8_0)) {
    Add-Content -Path $OutputFile -Value @(
        "``llama-bench`` found at ``$LlamaBenchBin``, but no ``-ModelQ4_0`` or ``-ModelQ8_0`` GGUF path was provided.",
        "",
        "To run matching Q4_0 / Q8_0 workloads:",
        '```powershell',
        '.\benchmarks\compare_llama_cpp.ps1 -ModelQ4_0 C:\path\to\model-q4_0.gguf -ModelQ8_0 C:\path\to\model-q8_0.gguf',
        '```'
    ) -Encoding UTF8
} else {
    if (-not [string]::IsNullOrWhiteSpace($ModelQ4_0)) {
        Invoke-LlamaBench -Label "Q4_0" -ModelPath $ModelQ4_0
    }
    if (-not [string]::IsNullOrWhiteSpace($ModelQ8_0)) {
        Invoke-LlamaBench -Label "Q8_0" -ModelPath $ModelQ8_0
    }
}

Get-Content -Path $OutputFile
