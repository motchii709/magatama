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

$GencodeFlags = New-Object System.Collections.Generic.List[string]
$MaxSmNum = 0
foreach ($arch in $ArchList) {
    $num = [int]($arch -replace '^sm_', '')
    if ($num -gt $MaxSmNum) { $MaxSmNum = $num }
    $GencodeFlags.Add("-gencode=arch=compute_$num,code=sm_$num")
}
$GencodeFlags.Add("-gencode=arch=compute_$MaxSmNum,code=compute_$MaxSmNum")

function Test-PtxasSpillGate {
    param([Parameter(Mandatory)][string]$LogPath, [switch]$AllowStack)
    $lines = Get-Content -Path $LogPath
    $records = New-Object System.Collections.Generic.List[PSCustomObject]
    $current = $null
    foreach ($line in $lines) {
        if ($line -match "ptxas info\s*:\s*Compiling entry function '([^']+)' for '(sm_\d+)'") {
            $current = [PSCustomObject]@{ Arch=$Matches[2]; Kernel=$Matches[1]; Registers=0; SmemBytes=0; StackBytes=0; SpillStores=0; SpillLoads=0 }
            $records.Add($current); continue
        }
        if ($null -eq $current) { continue }
        if ($line -match "(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads") {
            $current.StackBytes=[int]$Matches[1]; $current.SpillStores=[int]$Matches[2]; $current.SpillLoads=[int]$Matches[3]; continue
        }
        if ($line -match "ptxas info\s*:\s*Used\s+(\d+)\s+registers(?:,\s*(\d+)\s+bytes smem)?") {
            $current.Registers=[int]$Matches[1]; if ($Matches[2]) { $current.SmemBytes=[int]$Matches[2] }; continue
        }
    }
    if ($records.Count -eq 0) { Write-Error "[CI GATE FAIL] No ptxas entry functions found."; return $false }
    $violations = $records | Where-Object { ($_.SpillStores -gt 0) -or ($_.SpillLoads -gt 0) -or ((-not $AllowStack) -and ($_.StackBytes -gt 0)) }
    Write-Host ("ptxas 0-Spill Gate: audited={0} violations={1}" -f $records.Count, @($violations).Count)
    if (@($violations).Count -gt 0) {
        $violations | Format-Table Arch, Registers, StackBytes, SpillStores, SpillLoads, Kernel -AutoSize | Out-String | Write-Host -ForegroundColor Red
        return $false
    }
    Write-Host "[CI GATE PASS] All $($records.Count) kernel instances have 0 bytes spill." -ForegroundColor Green
    return $true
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

if ($Sources.Count -gt 0) {
    $DllOut = Join-Path $BuildPath "magatama_cuda.dll"
    $PtxLog = Join-Path $BuildPath "ptxas_dll.log"
    $NvccArgs = @("-O3", "-std=c++17", "--shared", "--ptxas-options=-v", "-DMAGATAMA_BUILDING_DLL", "-I$(Join-Path $RootDir 'include')", "-I$(Join-Path $RootDir 'kernels')", "-Xcompiler", "/LD /O2 /EHsc /MD /utf-8 /W3") + $GencodeFlags + $Sources + @("-o", $DllOut)
    Write-Host "[magatama] Building $DllOut ..."
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $Nvcc @NvccArgs 2>&1 | Tee-Object -FilePath $PtxLog
    $rc = $LASTEXITCODE; $ErrorActionPreference = $prev
    if ($rc -ne 0) { throw "[magatama] nvcc failed ($rc)" }
    if (-not (Test-PtxasSpillGate -LogPath $PtxLog -AllowStack:$AllowStackFrame)) { Remove-Item -Force -ErrorAction SilentlyContinue $DllOut; exit 1 }
}

if ($BuildBench) {
    $BenchCu = Join-Path $RootDir "tests\bench_dp4a_v4.cu"
    $BenchOut = Join-Path $BuildPath "bench_dp4a_v4.exe"
    $BenchLog = Join-Path $BuildPath "ptxas_bench.log"
    $BenchArgs = @("-O3", "-std=c++17", "--ptxas-options=-v", "-I$(Join-Path $RootDir 'include')", "-I$(Join-Path $RootDir 'kernels')", "-Xcompiler", "/O2 /EHsc /MD /utf-8") + $GencodeFlags + @($BenchCu, "-o", $BenchOut)
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $Nvcc @BenchArgs 2>&1 | Tee-Object -FilePath $BenchLog
    $rc = $LASTEXITCODE; $ErrorActionPreference = $prev
    if ($rc -ne 0) { throw "[magatama] bench nvcc failed ($rc)" }
    if (-not (Test-PtxasSpillGate -LogPath $BenchLog -AllowStack:$AllowStackFrame)) { Remove-Item -Force -ErrorAction SilentlyContinue $BenchOut; exit 1 }
}

$InferCpp = Join-Path $RootDir "src\magatama_infer.cpp"
$ImportLib = Join-Path $BuildPath "magatama_cuda.lib"
if ((-not $SkipInfer) -and (Test-Path $InferCpp) -and (Test-Path $ImportLib)) {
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
