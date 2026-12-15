#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Archs = "",
    [string]$OutDir = "build",
    [string]$Nvcc = "nvcc",
    [switch]$UseExternalNormsRope,
    [switch]$BuildBench,
    [switch]$SkipInfer,
    [switch]$AllowStackFrame,
    [switch]$Clean
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RootDir) { $RootDir = (Get-Location).Path }

$BuildPath = Join-Path $RootDir $OutDir
if ($Clean -and (Test-Path $BuildPath)) { Remove-Item -Recurse -Force $BuildPath }
New-Item -ItemType Directory -Force -Path $BuildPath | Out-Null

$nvccVerOutput = & $Nvcc --version 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) { throw "[magatama] Failed to execute '$Nvcc --version'." }
if ($nvccVerOutput -notmatch 'release\s+(\d+)\.(\d+)') { throw "[magatama] Could not parse CUDA version." }
$CudaMajor = [int]$Matches[1]
$CudaMinor = [int]$Matches[2]
Write-Host "[magatama] Detected CUDA $CudaMajor.$CudaMinor"

if ([string]::IsNullOrWhiteSpace($Archs)) {
    if ($CudaMajor -eq 12) {
        $ArchList = @("sm_61", "sm_75", "sm_86", "sm_89")
    } elseif ($CudaMajor -ge 13) {
        $ArchList = @("sm_75", "sm_86", "sm_89")
    } else {
        throw "[magatama] CUDA 12.0+ required."
    }
} else {
    $ArchList = $Archs.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }
}

if ($ArchList.Count -eq 0) {
    throw "[magatama] Empty -Archs list; specify comma-separated sm_XX targets (e.g. sm_75,sm_86,sm_89)."
}
$GencodeFlags = New-Object System.Collections.Generic.List[string]
$MaxSmNum = 0
foreach ($arch in $ArchList) {
    if ($arch -notmatch '^sm_(\d+)$') {
        throw "[magatama] Invalid CUDA arch '$arch' (expected sm_XX, e.g. sm_75)."
    }
    $num = [int]$Matches[1]
    if ($num -gt $MaxSmNum) { $MaxSmNum = $num }
    $GencodeFlags.Add("-gencode=arch=compute_$num,code=sm_$num")
}
$GencodeFlags.Add("-gencode=arch=compute_$MaxSmNum,code=compute_$MaxSmNum")

function Invoke-PtxasSpillGate {
    param([Parameter(Mandatory)][string]$LogPath, [switch]$AllowStack, [string[]]$ExpectArchs = @())
    $GateScript = Join-Path $RootDir "tools\check_ptxas_spill.py"
    $PyArgs = @($GateScript)
    if ($AllowStack) { $PyArgs += "--allow-stack-frame" }
    if ($ExpectArchs.Count -gt 0) { $PyArgs += @("--expect-archs", ($ExpectArchs -join ",")) }
    $PyArgs += $LogPath
    $out = & python @PyArgs
    $ok  = ($LASTEXITCODE -eq 0)
    $out | ForEach-Object { Write-Host $_ }
    return $ok
}

$Sources = New-Object System.Collections.Generic.List[string]
$EngineCu = Join-Path $RootDir "src\magatama_engine.cu"
if (Test-Path $EngineCu) { $Sources.Add($EngineCu) }
# Issue #44: kernels\deltanet_step.cu was dead code (all active DeltaNet kernels live in src\magatama_model.cu)
foreach ($rel in @("src\magatama_model.cu")) {
    $full = Join-Path $RootDir $rel
    if (Test-Path $full) { $Sources.Add($full) }
}
if ($UseExternalNormsRope) { $Sources.Add((Join-Path $RootDir "kernels\norms_rope.cu")) }

if ($Sources.Count -eq 0) {
    throw "[magatama] No CUDA source files found under '$RootDir\src'; cannot build magatama_cuda.dll."
}

$DllOut = Join-Path $BuildPath "magatama_cuda.dll"
$PtxLog = Join-Path $BuildPath "ptxas_dll.log"
$NvccArgs = @("-O3", "-std=c++17", "--shared", "--ptxas-options=-v", "-DMAGATAMA_BUILDING_DLL", "-I$(Join-Path $RootDir 'include')", "-I$(Join-Path $RootDir 'kernels')", "-Xcompiler", "/LD /O2 /EHsc /MD /utf-8 /W3") + $GencodeFlags + $Sources + @("-o", $DllOut)
Write-Host "[magatama] Building $DllOut ..."
$prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& $Nvcc @NvccArgs 2>&1 | Tee-Object -FilePath $PtxLog
$rc = $LASTEXITCODE; $ErrorActionPreference = $prev
if ($rc -ne 0) { throw "[magatama] nvcc failed ($rc)" }
if (-not (Invoke-PtxasSpillGate -LogPath $PtxLog -AllowStack:$AllowStackFrame -ExpectArchs $ArchList)) { Remove-Item -Force -ErrorAction SilentlyContinue $DllOut; exit 1 }

if ($BuildBench) {
    $BenchCu = Join-Path $RootDir "tests\bench_dp4a_v4.cu"
    if (-not (Test-Path $BenchCu)) { throw "[magatama] Missing benchmark source: $BenchCu" }
    $BenchOut = Join-Path $BuildPath "bench_dp4a_v4.exe"
    $BenchLog = Join-Path $BuildPath "ptxas_bench.log"
    $BenchArgs = @("-O3", "-std=c++17", "--ptxas-options=-v", "-I$(Join-Path $RootDir 'include')", "-I$(Join-Path $RootDir 'kernels')", "-Xcompiler", "/O2 /EHsc /MD /utf-8") + $GencodeFlags + @($BenchCu, "-o", $BenchOut)
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $Nvcc @BenchArgs 2>&1 | Tee-Object -FilePath $BenchLog
    $rc = $LASTEXITCODE; $ErrorActionPreference = $prev
    if ($rc -ne 0) { throw "[magatama] bench nvcc failed ($rc)" }
    if (-not (Invoke-PtxasSpillGate -LogPath $BenchLog -AllowStack:$AllowStackFrame -ExpectArchs $ArchList)) { Remove-Item -Force -ErrorAction SilentlyContinue $BenchOut; exit 1 }
}

$InferCpp = Join-Path $RootDir "src\magatama_infer.cpp"
$ImportLib = Join-Path $BuildPath "magatama_cuda.lib"
if (-not $SkipInfer) {
    if (-not (Test-Path $InferCpp)) { throw "[magatama] Missing runner source: $InferCpp" }
    if (-not (Test-Path $ImportLib)) { throw "[magatama] Missing import library: $ImportLib" }
    $InferObj = Join-Path $BuildPath "magatama_infer.obj"
    $InferExe = Join-Path $BuildPath "magatama_infer.exe"
    Write-Host "[magatama] Building $InferExe ..."
    $ClArgs = @(
        "/nologo", "/O2", "/std:c++17", "/EHsc", "/MD", "/utf-8", "/W3",
        "/I$(Join-Path $RootDir 'include')",
        $InferCpp,
        "/Fo:$InferObj",
        "/Fe:$InferExe",
        "/link", $ImportLib
    )
    & cl.exe @ClArgs
    if ($LASTEXITCODE -ne 0) { throw "[magatama] cl.exe failed building magatama_infer.exe ($LASTEXITCODE)" }
}
Write-Host "[magatama] Build complete." -ForegroundColor Green
