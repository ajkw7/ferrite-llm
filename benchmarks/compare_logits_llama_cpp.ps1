param(
    [string]$SmolLm2Gguf = "",
    [string]$Qwen25Gguf = "",
    [string]$SmolLm2RefLogits = "",
    [string]$Qwen25RefLogits = "",
    [string]$Prompt = "The capital of France is",
    [string]$Tokens = "",
    [string]$Backend = "scalar",
    [int]$TopK = 10,
    [int]$Threads = 1,
    [int]$DecodeSteps = 0,
    [string]$LlamaCppBin = "",
    [string]$PythonBin = "python",
    [string]$OutFile = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyScript = Join-Path $ScriptDir "compare_logits_llama_cpp.py"

if ([string]::IsNullOrWhiteSpace($SmolLm2Gguf) -and [string]::IsNullOrWhiteSpace($Qwen25Gguf)) {
    Write-Host "No GGUF models provided. Usage:"
    Write-Host "  .\benchmarks\compare_logits_llama_cpp.ps1 -SmolLm2Gguf C:\path\to\smollm2.gguf -Qwen25Gguf C:\path\to\qwen2.5.gguf"
    Write-Host "Optional flags: -LlamaCppBin <path> -SmolLm2RefLogits <json> -Qwen25RefLogits <json> -Backend scalar|avx2|wgpu|cubecl-wgpu|cubecl-cuda -OutFile <json>"
    exit 0
}

$pyCmd = Get-Command $PythonBin -ErrorAction SilentlyContinue
if ($null -eq $pyCmd) {
    Write-Error "Python binary '$PythonBin' was not found on PATH (pass -PythonBin to override)."
    exit 1
}

$ArgsList = @(
    $PyScript,
    "--backend", $Backend,
    "--top-k", "$TopK",
    "--threads", "$Threads",
    "--decode-steps", "$DecodeSteps"
)

if (-not [string]::IsNullOrWhiteSpace($SmolLm2Gguf)) {
    $ArgsList += @("--smollm2", $SmolLm2Gguf)
}
if (-not [string]::IsNullOrWhiteSpace($Qwen25Gguf)) {
    $ArgsList += @("--qwen25", $Qwen25Gguf)
}
if (-not [string]::IsNullOrWhiteSpace($SmolLm2RefLogits)) {
    $ArgsList += @("--smollm2-ref-logits", $SmolLm2RefLogits)
}
if (-not [string]::IsNullOrWhiteSpace($Qwen25RefLogits)) {
    $ArgsList += @("--qwen25-ref-logits", $Qwen25RefLogits)
}
if (-not [string]::IsNullOrWhiteSpace($Tokens)) {
    $ArgsList += @("--tokens", $Tokens)
} else {
    $ArgsList += @("--prompt", $Prompt)
}
if (-not [string]::IsNullOrWhiteSpace($LlamaCppBin)) {
    $ArgsList += @("--llama-cpp-bin", $LlamaCppBin)
}
if (-not [string]::IsNullOrWhiteSpace($OutFile)) {
    $ArgsList += @("--out", $OutFile)
}

& $pyCmd.Source @ArgsList
exit $LASTEXITCODE
