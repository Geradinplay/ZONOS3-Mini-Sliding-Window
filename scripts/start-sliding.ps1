param(
    [Parameter(Mandatory=$true)][string]$ModelDir,
    [ValidateSet('auto','cpu','cuda','vulkan')][string]$Backend = 'auto',
    [string]$Device = '0',
    [string]$HostAddress = '127.0.0.1',
    [ValidateRange(1,65535)][int]$Port = 5020,
    [ValidateRange(1,8192)][int]$MaxTokens = 600
)
$ErrorActionPreference = 'Stop'
$server = Join-Path $PSScriptRoot 'zonos3-server.exe'
$models = (Resolve-Path -LiteralPath $ModelDir).Path
$backbone = Join-Path $models 'backbone-ptq.gguf'
$zac = Join-Path $models 'zac-keep2.gguf'
$buildInfo = Join-Path $PSScriptRoot 'build-info.json'
$hasCuda = $false
$hasVulkan = $false
if (Test-Path -LiteralPath $buildInfo) {
    $info = Get-Content -LiteralPath $buildInfo -Raw | ConvertFrom-Json
    $hasCuda = $info.cuda_enabled
    $hasVulkan = $info.vulkan_enabled
}
if ($Backend -eq 'auto') { $Backend = if ($hasCuda) { 'cuda' } elseif ($hasVulkan) { 'vulkan' } else { 'cpu' } }
if ($Backend -eq 'cuda' -and (Test-Path -LiteralPath $buildInfo) -and -not $hasCuda) {
    throw 'This is the CPU-only archive. Choose -Backend cpu or download the CUDA archive.'
}
if ($Backend -eq 'vulkan' -and (Test-Path -LiteralPath $buildInfo) -and -not $hasVulkan) {
    throw 'This archive does not include Vulkan. Download the Vulkan or CUDA+Vulkan archive.'
}
foreach ($path in @($server,$backbone,$zac)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file not found: $path" }
}
$oldPath = $env:PATH
$oldCuda = $env:CUDA_VISIBLE_DEVICES
$oldDisableVk = $env:GGML_DISABLE_VULKAN
$oldVk = $env:GGML_VK_VISIBLE_DEVICES
$oldBackend = $env:ZONOS3_BACKEND
try {
    $env:PATH = "$PSScriptRoot;$env:PATH"
    $env:ZONOS3_BACKEND = $Backend
    $env:GGML_VK_VISIBLE_DEVICES = $null
    $env:GGML_DISABLE_VULKAN = if ($Backend -eq 'vulkan') { $null } else { '1' }
    $env:CUDA_VISIBLE_DEVICES = if ($Backend -eq 'cuda') { $Device } else { '-1' }
    if ($Backend -eq 'vulkan') { $env:GGML_VK_VISIBLE_DEVICES = $Device }
    $mode = if ($Backend -eq 'cpu') { '--cpu' } else { '--gpu' }
    Write-Host 'ZONOS3-Mini-Sliding-Window — experimental; long-run voice stability is not accepted.'
    & $server $backbone --zac $zac $mode --host $HostAddress --port $Port --batch 1 --max $MaxTokens --zac-threads 1
    $code = $LASTEXITCODE
} finally {
    $env:PATH = $oldPath
    $env:CUDA_VISIBLE_DEVICES = $oldCuda
    $env:GGML_DISABLE_VULKAN = $oldDisableVk
    $env:GGML_VK_VISIBLE_DEVICES = $oldVk
    $env:ZONOS3_BACKEND = $oldBackend
}
exit $code
