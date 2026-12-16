#Requires -Version 5.1
<#
.SYNOPSIS
    All-Model Magatama (Baseline / MTP / DFlash / EAGLE-3 / EAGLE-3-Tree) vs llama.cpp Benchmark Suite.
.DESCRIPTION
    Benchmarks all local .mgtm models in E:\LLM\models on a coding task (LRU Cache, 128 tok)
    and compares directly against llama-bench with optimal low-VRAM flags (-fa 1 -ctk q8_0 -ctv q8_0).
    Use -WaitForGpuIdle to wait until background GPU jobs (e.g. QLoRA training) finish before starting.
#>
[CmdletBinding()]
param(
    [string]$ModelDir    = "E:\LLM\models",
    [string]$Exe         = "G:\Playgrounds\magatama\build\magatama_infer.exe",
    [string]$OutMarkdown = "G:\Playgrounds\magatama\build\bench_all_vs_llama.md",
    [int]$MaxCtx         = 4096,
    [int]$MaxTokens      = 128,
    [switch]$WaitForGpuIdle,
    [int]$MaxGpuUtilPct  = 15,
    [int]$MinFreeVramMiB = 3400
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($WaitForGpuIdle) {
    Write-Host "[bench_all] Waiting for GPU idle (util <= ${MaxGpuUtilPct}%, free VRAM >= ${MinFreeVramMiB} MiB)..."
    while ($true) {
        $line = (& nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($line) {
            $parts = $line -split ","
            $util = [int]$parts[0].Trim()
            $free = [int]$parts[1].Trim()
            if ($util -le $MaxGpuUtilPct -and $free -ge $MinFreeVramMiB) {
                Write-Host "[bench_all] GPU ready: util=${util}%, free=${free} MiB"
                break
            }
            Write-Host "[bench_all] $(Get-Date -Format 'HH:mm:ss') busy: util=${util}%, free=${free} MiB (sleeping 60s)"
        }
        Start-Sleep -Seconds 60
    }
}

$CodePrompt = "Write a clean, self-contained Python 3 implementation of an O(1) LRU cache class named LRUCache(capacity: int) with get(key) and put(key, value) methods using an internal doubly linked list (do not use OrderedDict). Include a brief example usage."
$Tok4B = Join-Path $ModelDir "qwen3.5-4b\tokenizer.json"
$Tok9B = Join-Path $ModelDir "qwen3.5-9b\tokenizer.json"

$Cases = @(
    @{ Name="Qwen3.5-4B q3-rco";       Model="qwen3.5-4b-magatama-q3-rco.mgtm";  Tok=$Tok4B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-4B q3-rco + MTP"; Model="qwen3.5-4b-magatama-q3-rco.mgtm";  Tok=$Tok4B; Mode="mtp";      Drafter="qwen3.5-4b-mtp-q3.mgtm"; VerifyM=0 },
    @{ Name="Qwen3.5-4B qep-q2m";      Model="qwen3.5-4b-magatama-qep-q2m.mgtm"; Tok=$Tok4B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-4B qep-q2m + MTP";Model="qwen3.5-4b-magatama-qep-q2m.mgtm"; Tok=$Tok4B; Mode="mtp";      Drafter="qwen3.5-4b-mtp-q3.mgtm"; VerifyM=0 },

    @{ Name="Qwen3.5-9B qep-q2";       Model="qwen3.5-9b-magatama-qep-q2.mgtm";  Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-9B qep-q2m";      Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-9B qep-q2m + MTP";Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="mtp";      Drafter="qwen3.5-9b-mtp-q3.mgtm"; VerifyM=0 },
    @{ Name="Qwen3.5-9B qep-q2m + DFlash-q2 (M=4)"; Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="dflash"; Drafter="qwen3.5-9b-dflash-q2.mgtm"; VerifyM=4 },
    @{ Name="Qwen3.5-9B qep-q2m + DFlash-q2 (M=8)"; Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="dflash"; Drafter="qwen3.5-9b-dflash-q2.mgtm"; VerifyM=8 },
    @{ Name="Qwen3.5-9B qep-q2m + DFlash-q3 (M=8)"; Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="dflash"; Drafter="qwen3.5-9b-dflash-q3.mgtm"; VerifyM=8 },
    @{ Name="Qwen3.5-9B qep-q2m + EAGLE3-v32k";     Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="eagle3"; Drafter="qwen3.5-9b-eagle3-hf-i3072-v32k-q3m.mgtm"; VerifyM=4 },
    @{ Name="Qwen3.5-9B qep-q2m + EAGLE3-Tree";     Model="qwen3.5-9b-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="eagle3-tree"; Drafter="qwen3.5-9b-eagle3-hf-i3072-v32k-q3m.mgtm"; VerifyM=0 },

    @{ Name="Qwen3.5-9B q3-rco";       Model="qwen3.5-9b-magatama-q3-rco.mgtm";  Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-9B q3-rco + MTP"; Model="qwen3.5-9b-magatama-q3-rco.mgtm";  Tok=$Tok9B; Mode="mtp";      Drafter="qwen3.5-9b-mtp-q3.mgtm"; VerifyM=0 },
    @{ Name="Qwen3.5-9B q3-rco + DFlash-q2 (M=4)"; Model="qwen3.5-9b-magatama-q3-rco.mgtm"; Tok=$Tok9B; Mode="dflash"; Drafter="qwen3.5-9b-dflash-q2.mgtm"; VerifyM=4 },
    @{ Name="Qwen3.5-9B q3-rco + DFlash-q2 (M=8)"; Model="qwen3.5-9b-magatama-q3-rco.mgtm"; Tok=$Tok9B; Mode="dflash"; Drafter="qwen3.5-9b-dflash-q2.mgtm"; VerifyM=8 },
    @{ Name="Qwen3.5-9B q3-rco + EAGLE3-v32k";     Model="qwen3.5-9b-magatama-q3-rco.mgtm"; Tok=$Tok9B; Mode="eagle3"; Drafter="qwen3.5-9b-eagle3-hf-i3072-v32k-q3m.mgtm"; VerifyM=4 },

    @{ Name="Qwen3.5-9B q3";           Model="qwen3.5-9b-magatama-q3.mgtm";      Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-9B q4h";          Model="qwen3.5-9b-magatama-q4h.mgtm";     Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="Qwen3.5-9B v1";           Model="qwen3.5-9b-magatama-v1.mgtm";      Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },

    @{ Name="MiMo-9B qep-q2m";         Model="mimo-v2.6-distill-qwen-9b-magatama-qep-q2m.mgtm";            Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 },
    @{ Name="MiMo-9B-Ablit qep-q2m";   Model="mimo-v2.6-distill-qwen-9b-ablitrated-magatama-qep-q2m.mgtm"; Tok=$Tok9B; Mode="baseline"; Drafter=""; VerifyM=0 }
)

$Rows = @()
foreach ($c in $Cases) {
    $mPath = Join-Path $ModelDir $c.Model
    if (-not (Test-Path -LiteralPath $mPath)) { continue }
    $cli = @("--model", $mPath, "--tokenizer", $c.Tok, "--mode", $c.Mode, "--chat", "--no-think",
             "--prompt", $CodePrompt, "--max-tokens", "$MaxTokens", "--max-ctx", "$MaxCtx", "--bench")
    if ($c.Drafter) {
        $dPath = Join-Path $ModelDir $c.Drafter
        if (-not (Test-Path -LiteralPath $dPath)) { continue }
        if ($c.Mode -eq "mtp") { $cli += @("--mtp", $dPath) }
        elseif ($c.Mode -eq "dflash") { $cli += @("--dflash", $dPath) }
        elseif ($c.Mode -like "eagle3*") { $cli += @("--eagle3", $dPath) }
    }
    if ($c.VerifyM -gt 0) { $cli += @("--verify-m", "$($c.VerifyM)") }

    Write-Host "[RUN] $($c.Name) ..."
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $out = (& $Exe @cli 2>&1 | Out-String)
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap

    $pfTps = "-"; $decGpu = "-"; $decWall = "-"; $acc = "-"; $emit = "-"
    if ($out -match "Prefill\s*:.*?GPU=[\d.]+\s*ms\s*\(([\d.]+)\s*tok/s\)") { $pfTps = $Matches[1] }
    if ($out -match "Decode\s*:.*?GPU=[\d.]+\s*ms/tok\s*\(([\d.]+)\s*tok/s\)\s*\|\s*Wall=[\d.]+\s*ms/tok\s*\(([\d.]+)\s*tok/s\)") {
        $decGpu = $Matches[1]; $decWall = $Matches[2]
    }
    if ($out -match "avg emit:\s*([\d.]+),.*?accept rate:\s*([\d.]+%)") {
        $emit = $Matches[1]; $acc = $Matches[2]
    }
    $Rows += [pscustomobject]@{
        Case=$c.Name; RC=$rc; PrefillTps=$pfTps; DecodeGpuTps=$decGpu; DecodeWallTps=$decWall; AvgEmit=$emit; AcceptRate=$acc
    }
}

$LlamaRows = @()
$LlamaBench = Get-Command llama-bench -ErrorAction SilentlyContinue
$MiMoGguf = Join-Path $ModelDir "mimo-v2.6-distill-qwen-9b-ablitrated\MiMo-V2.6-Distill-Qwen-9B-Ablitrated-Q4_K_M.gguf"
if ($LlamaBench -and (Test-Path -LiteralPath $MiMoGguf)) {
    foreach ($ngl in @(14, 18, 22, 99)) {
        Write-Host "[LLAMA] MiMo-9B-Ablit Q4_K_M (-ngl $ngl -fa 1 -ctk q8_0 -ctv q8_0) ..."
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $lout = (& llama-bench -m $MiMoGguf -ngl $ngl -fa 1 -ctk q8_0 -ctv q8_0 -p 128 -n 128 -r 3 -o md 2>&1 | Out-String)
        $ErrorActionPreference = $prevEap
        $LlamaRows += "### llama-bench (-ngl $ngl)`n$lout"
    }
}

$md = @("# Magatama All-Model vs llama.cpp Benchmark (Code Task, 128 tok, max_ctx=$MaxCtx)", "")
$md += "| Case | RC | Prefill GPU (tok/s) | Decode GPU (tok/s) | Decode Wall (tok/s) | Avg Emit | Accept Rate |"
$md += "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
foreach ($r in $Rows) {
    $md += "| $($r.Case) | $($r.RC) | $($r.PrefillTps) | $($r.DecodeGpuTps) | $($r.DecodeWallTps) | $($r.AvgEmit) | $($r.AcceptRate) |"
}
if ($LlamaRows.Count -gt 0) {
    $md += "", "## llama.cpp (llama-bench, -fa 1 -ctk q8_0 -ctv q8_0)", ""
    $md += $LlamaRows
}
Set-Content -Path $OutMarkdown -Value ($md -join "`n") -Encoding UTF8
Write-Host "[DONE] Report saved to $OutMarkdown"
