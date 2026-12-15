#Requires -Version 5.1
<#
.SYNOPSIS
    Magatama Multi-Task Fair Benchmark Suite (Code + JA Essay + EN Reasoning x 5 Modes).
.DESCRIPTION
    Runs build\magatama_infer.exe across 3 standardized tasks (Code, JA Essay with
    automated repetition-loop check, EN Reasoning) and 5 decoding modes
    (baseline, mtp, dflash, dspark, dfly), then prints a reproducible summary table.
    Single-task verbatim copy/echo benchmarks are intentionally excluded.
#>
[CmdletBinding()]
param(
    [string]$Model     = $env:MAGATAMA_MODEL,
    [string]$Tokenizer = $env:MAGATAMA_TOKENIZER,
    [string]$Mtp       = $env:MAGATAMA_MTP,
    [string]$Dflash    = $env:MAGATAMA_DFLASH,
    [int]$MaxCtx       = 4096,
    [int]$MaxTokens    = 128,
    [string]$Exe       = "",
    [string[]]$Modes   = @("baseline", "mtp", "dflash", "dspark", "dfly"),
    [string[]]$Tasks   = @("code", "ja_essay", "en_reasoning"),
    [string]$LogDir    = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir   = Split-Path -Parent $ScriptDir
if ([string]::IsNullOrWhiteSpace($Exe)) {
    $Exe = Join-Path $RootDir "build\magatama_infer.exe"
}

foreach ($req in @(
    @{ Name = "Executable"; Path = $Exe; Hint = "Build with build.ps1 or pass -Exe" },
    @{ Name = "Model";      Path = $Model; Hint = "Pass -Model <path> or set MAGATAMA_MODEL" },
    @{ Name = "Tokenizer";  Path = $Tokenizer; Hint = "Pass -Tokenizer <path> or set MAGATAMA_TOKENIZER" }
)) {
    if ([string]::IsNullOrWhiteSpace($req.Path) -or -not (Test-Path -LiteralPath $req.Path)) {
        throw "[bench_suite] Required $($req.Name) not found: '$($req.Path)'. $($req.Hint)."
    }
}

if (-not [string]::IsNullOrWhiteSpace($LogDir)) {
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
}

# Probe CLI flags from --help so this script adapts cleanly to magatama_infer.exe
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$HelpText = (& $Exe --help 2>&1 | Out-String)
$ErrorActionPreference = $prevEap

$ModeFlag = $null
foreach ($cand in @("--spec-mode", "--mode", "--spec")) {
    if ($HelpText -match [regex]::Escape($cand)) { $ModeFlag = $cand; break }
}
$MtpFlag = $null
foreach ($cand in @("--mtp-model", "--mtp")) {
    if ($HelpText -match [regex]::Escape($cand)) { $MtpFlag = $cand; break }
}
$DflashFlag = $null
foreach ($cand in @("--dflash-model", "--dflash")) {
    if ($HelpText -match [regex]::Escape($cand)) { $DflashFlag = $cand; break }
}

# 3 Standardized Fair Benchmark Tasks (no copy/echo benchmarks)
$TaskDefs = [ordered]@{
    "code" = @{
        Label  = "Code (LRU Cache)"
        Prompt = "Write a clean, self-contained Python 3 implementation of an O(1) LRU cache class named LRUCache(capacity: int) with get(key) and put(key, value) methods using an internal doubly linked list (do not use OrderedDict). Include a brief example usage."
    }
    "ja_essay" = @{
        Label  = "JA Essay (Repetition Check)"
        # Pure-ASCII Base64 of UTF-8 Japanese essay prompt (immune to PowerShell 5.1 ANSI/CP932 parsing)
        Prompt = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String("NEdCIFZSQU0g44GuIEdQVSDjgaflpKfopo/mqKHoqIDoqp7jg6Ljg4fjg6vjgpLjg63jg7zjgqvjg6vlrp/ooYzjgZnjgovjgZ/jgoHjgavjgIHkvY7jg5Pjg4Pjg4jph4/lrZDljJbvvIgzLWJpdC80LWJpdO+8ieOBqCBHYXRlZCBEZWx0YU5ldOODu0Z1bGwgQXR0ZW50aW9uIOOBruODj+OCpOODluODquODg+ODieani+mAoOOBjOOBqeOBruOCiOOBhuOBq+W9ueeri+OBpOOBruOBi+OAgeaKgOihk+eahOOBquS7lee1hOOBv+OBqOWIqeeCueODu+iqsumhjOOCkuiHqueEtuOBquaXpeacrOiqnuOBp+WIhuOBi+OCiuOChOOBmeOBj+ino+iqrOOBl+OBpuOBj+OBoOOBleOBhOOAgg=="))
    }
    "en_reasoning" = @{
        Label  = "EN Reasoning (Multi-Step)"
        Prompt = "A warehouse has three conveyor belts A, B, and C. Belt A moves 18 boxes per minute, Belt B moves 24 boxes per minute, and Belt C moves 30 boxes per minute. All three start together at 09:00. At 09:10, Belt B stops for 5 minutes for maintenance, while Belts A and C keep running. After Belt B restarts, how many additional minutes does it take until the total number of boxes moved by all three belts reaches exactly 2,160? Show your step-by-step calculation and state the final clock time."
    }
}

function Test-RepetitionLoop {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text) -or $Text.Length -lt 80) {
        return "SHORT"
    }
    # Normalize whitespace for sliding-window n-gram repetition detection
    $clean = ($Text -replace '\s+', ' ').Trim()
    if ($clean.Length -lt 80) { return "SHORT" }

    $win = 24
    $counts = @{}
    $maxRepeat = 1
    for ($i = 0; $i -le ($clean.Length - $win); $i += 4) {
        $sub = $clean.Substring($i, $win)
        if ($counts.ContainsKey($sub)) {
            $counts[$sub]++
            if ($counts[$sub] -gt $maxRepeat) { $maxRepeat = $counts[$sub] }
        } else {
            $counts[$sub] = 1
        }
    }
    if ($maxRepeat -ge 4) {
        return "LOOP(x$maxRepeat)"
    }
    return "PASS"
}

function Parse-BenchMetrics {
    param([string]$RawOutput, [double]$WallSec)

    $decodeTps  = $null
    $prefillTps = $null
    $ttftMs     = $null
    $genTokens  = $null
    $acceptStr  = "-"

    # Issue #48: Parse [TIMING] lines explicitly line-by-line (never misattribute Prefill as Decode)
    foreach ($line in ($RawOutput -split "`r?`n")) {
        if ($line -match '^\s*Prefill\s*:') {
            if ($line -match '\((\d+(?:\.\d+)?)\s*tok/s\)') {
                $prefillTps = [double]$Matches[1]
            }
            if ($null -eq $ttftMs) {
                if ($line -match 'Wall/TTFT\s*=\s*(\d+(?:\.\d+)?)\s*ms') {
                    $ttftMs = [double]$Matches[1]
                } elseif ($line -match 'in\s+(\d+(?:\.\d+)?)\s*ms') {
                    $ttftMs = [double]$Matches[1]
                }
            }
        } elseif ($line -match '^\s*Decode\s*:') {
            if ($line -match 'GPU\s*=\s*[0-9.]+\s*ms/tok\s*\((\d+(?:\.\d+)?)\s*tok/s\)') {
                $decodeTps = [double]$Matches[1]
            } elseif ($line -match 'Wall\s*=\s*[0-9.]+\s*ms/tok\s*\((\d+(?:\.\d+)?)\s*tok/s\)') {
                $decodeTps = [double]$Matches[1]
            } elseif ($line -match '\((\d+(?:\.\d+)?)\s*tok/s\)') {
                $decodeTps = [double]$Matches[1]
            }
            if ($line -match '\((\d+)\s*total\s*tok(?:en)?s?\)') {
                $genTokens = [int]$Matches[1]
            } elseif ($line -match '\((\d+)\s*tok(?:en)?s?\)') {
                $genTokens = [int]$Matches[1]
            } elseif ($line -match '(\d+)\s*steps') {
                $genTokens = [int]$Matches[1]
            }
        } elseif ($line -match '(?i)^\s*TTFT\s*[:=]\s*(\d+(?:\.\d+)?)\s*ms') {
            $ttftMs = [double]$Matches[1]
        }
        if ($acceptStr -eq "-" -and $line -match '(?i)(?:accept(?:ance)?(?:\s*rate)?|avg[_\s]?acc|tok/step)\s*[:=]\s*([0-9.]+%?)') {
            $acceptStr = $Matches[1]
        }
    }

    # Strip obvious diagnostic/benchmark lines before running repetition check
    $genLines = ($RawOutput -split "`r?`n") | Where-Object {
        $_ -notmatch '^\s*\[(magatama|bench|info|spec|load|prefill|decode|timing|stats)\b' -and
        $_ -notmatch '(?i)^\s*(prefill|decode|ttft|total|vram|loaded|model|tokenizer)\s*[:=]'
    }
    $repCheck = Test-RepetitionLoop -Text ($genLines -join "`n")

    return [PSCustomObject]@{
        GenTokens  = $genTokens
        DecodeTps  = $decodeTps
        PrefillTps = $prefillTps
        TtftMs     = $ttftMs
        Accept     = $acceptStr
        RepCheck   = $repCheck
    }
}

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$TempDir   = Join-Path ([System.IO.Path]::GetTempPath()) ("magatama_bench_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

$Results = New-Object System.Collections.Generic.List[PSCustomObject]

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Magatama Fair Multi-Task Benchmark Suite" -ForegroundColor Cyan
Write-Host " Exe       : $Exe"
Write-Host " Model     : $Model"
Write-Host " Tokenizer : $Tokenizer"
Write-Host " MTP       : $Mtp"
Write-Host " DFlash    : $Dflash"
Write-Host " MaxCtx    : $MaxCtx | MaxTokens: $MaxTokens"
Write-Host " Modes     : $($Modes -join ', ')"
Write-Host " Tasks     : $($Tasks -join ', ')"
Write-Host "================================================================================" -ForegroundColor Cyan

try {
    foreach ($taskKey in $Tasks) {
        if (-not $TaskDefs.Contains($taskKey)) {
            Write-Warning "[bench_suite] Unknown task '$taskKey' -- skipping."
            continue
        }
        $taskInfo = $TaskDefs[$taskKey]
        $promptFile = Join-Path $TempDir "$taskKey.txt"
        [System.IO.File]::WriteAllText($promptFile, $taskInfo.Prompt, $Utf8NoBom)

        foreach ($modeRaw in $Modes) {
            $mode = $modeRaw.Trim().ToLowerInvariant()
            $skipReason = $null

            $argsList = New-Object System.Collections.Generic.List[string]
            $argsList.Add("--model");       $argsList.Add($Model)
            $argsList.Add("--tokenizer");   $argsList.Add($Tokenizer)
            $argsList.Add("--prompt-file"); $argsList.Add($promptFile)
            $argsList.Add("--max-tokens");  $argsList.Add($MaxTokens.ToString())
            $argsList.Add("--max-ctx");     $argsList.Add($MaxCtx.ToString())
            $argsList.Add("--chat")
            $argsList.Add("--no-think")
            $argsList.Add("--bench")

            if ($mode -ne "baseline") {
                if (-not $ModeFlag) {
                    $skipReason = "SKIP(no-spec-flag)"
                } else {
                    $argsList.Add($ModeFlag)
                    $argsList.Add($mode)
                }

                $hasMtpFile  = (-not [string]::IsNullOrWhiteSpace($Mtp) -and (Test-Path -LiteralPath $Mtp))
                $needsMtp    = ($mode -eq "mtp" -or $mode -eq "dfly" -or ($mode -eq "dspark" -and $hasMtpFile))
                $needsDflash = ($mode -eq "dflash" -or $mode -eq "dfly" -or ($mode -eq "dspark" -and -not $hasMtpFile))

                if (-not $skipReason -and $needsMtp) {
                    if ([string]::IsNullOrWhiteSpace($Mtp) -or -not (Test-Path -LiteralPath $Mtp)) {
                        $skipReason = "SKIP(no-mtp-file)"
                    } elseif (-not $MtpFlag) {
                        $skipReason = "SKIP(no-mtp-flag)"
                    } else {
                        $argsList.Add($MtpFlag); $argsList.Add($Mtp)
                    }
                }
                if (-not $skipReason -and $needsDflash) {
                    if ([string]::IsNullOrWhiteSpace($Dflash) -or -not (Test-Path -LiteralPath $Dflash)) {
                        $skipReason = "SKIP(no-dflash-file)"
                    } elseif (-not $DflashFlag) {
                        $skipReason = "SKIP(no-dflash-flag)"
                    } else {
                        $argsList.Add($DflashFlag); $argsList.Add($Dflash)
                    }
                }
            }

            if ($skipReason) {
                Write-Host ("[{0,-12}] [{1,-8}] {2}" -f $taskKey, $mode, $skipReason) -ForegroundColor Yellow
                $Results.Add([PSCustomObject]@{
                    Task        = $taskKey
                    Mode        = $mode
                    Tokens      = "-"
                    DecodeTokS  = $null
                    PrefillTokS = $null
                    TtftMs      = $null
                    Accept      = "-"
                    Repetition  = "-"
                    WallSec     = 0.0
                    Status      = $skipReason
                })
                continue
            }

            Write-Host ("[{0,-12}] [{1,-8}] Running..." -f $taskKey, $mode) -NoNewline
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            $rawLines = & $Exe @argsList 2>&1
            $exitCode = $LASTEXITCODE
            $ErrorActionPreference = $prevEap
            $sw.Stop()

            $rawText = ($rawLines | Out-String)
            $wallSec = [Math]::Round($sw.Elapsed.TotalSeconds, 2)

            if (-not [string]::IsNullOrWhiteSpace($LogDir)) {
                $logFile = Join-Path $LogDir "${taskKey}_${mode}.log"
                [System.IO.File]::WriteAllText($logFile, $rawText, $Utf8NoBom)
            }

            if ($exitCode -ne 0) {
                Write-Host (" FAIL (exit={0}, {1}s)" -f $exitCode, $wallSec) -ForegroundColor Red
                $Results.Add([PSCustomObject]@{
                    Task        = $taskKey
                    Mode        = $mode
                    Tokens      = "-"
                    DecodeTokS  = $null
                    PrefillTokS = $null
                    TtftMs      = $null
                    Accept      = "-"
                    Repetition  = "ERR"
                    WallSec     = $wallSec
                    Status      = "FAIL($exitCode)"
                })
                continue
            }

            $m = Parse-BenchMetrics -RawOutput $rawText -WallSec $wallSec
            $decStr = if ($null -ne $m.DecodeTps) { "{0:F2}" -f $m.DecodeTps } else { "-" }
            Write-Host (" OK | decode={0} tok/s | accept={1} | rep={2} | {3}s" -f $decStr, $m.Accept, $m.RepCheck, $wallSec) -ForegroundColor Green

            $Results.Add([PSCustomObject]@{
                Task        = $taskKey
                Mode        = $mode
                Tokens      = if ($null -ne $m.GenTokens) { $m.GenTokens } else { $MaxTokens }
                DecodeTokS  = if ($null -ne $m.DecodeTps) { [Math]::Round($m.DecodeTps, 2) } else { $null }
                PrefillTokS = if ($null -ne $m.PrefillTps) { [Math]::Round($m.PrefillTps, 2) } else { $null }
                TtftMs      = if ($null -ne $m.TtftMs) { [Math]::Round($m.TtftMs, 1) } else { $null }
                Accept      = $m.Accept
                Repetition  = $m.RepCheck
                WallSec     = $wallSec
                Status      = "OK"
            })
        }
    }
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -Recurse -Force -LiteralPath $TempDir -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "=== Per-Task & Mode Summary ===" -ForegroundColor Cyan
$Results | Format-Table Task, Mode, Tokens, DecodeTokS, PrefillTokS, TtftMs, Accept, Repetition, WallSec, Status -AutoSize

# Per-Mode Aggregate Summary (mean Decode tok/s & speedup vs baseline)
$baseOk = @($Results | Where-Object { $_.Mode -eq "baseline" -and $_.Status -eq "OK" -and $null -ne $_.DecodeTokS })
$baseMean = if ($baseOk.Count -gt 0) { ($baseOk | Measure-Object -Property DecodeTokS -Average).Average } else { $null }

$ModeSummary = New-Object System.Collections.Generic.List[PSCustomObject]
foreach ($modeRaw in $Modes) {
    $mode = $modeRaw.Trim().ToLowerInvariant()
    $rows = @($Results | Where-Object { $_.Mode -eq $mode })
    $okRows = @($rows | Where-Object { $_.Status -eq "OK" -and $null -ne $_.DecodeTokS })
    $meanDec = if ($okRows.Count -gt 0) { [Math]::Round(($okRows | Measure-Object -Property DecodeTokS -Average).Average, 2) } else { $null }
    $speedup = if ($null -ne $meanDec -and $null -ne $baseMean -and $baseMean -gt 0) {
        "{0:F2}x" -f ($meanDec / $baseMean)
    } else { "-" }
    $repPass = @($rows | Where-Object { $_.Repetition -eq "PASS" }).Count

    $ModeSummary.Add([PSCustomObject]@{
        Mode           = $mode
        PassedTasks    = "$($okRows.Count)/$($rows.Count)"
        MeanDecodeTokS = if ($null -ne $meanDec) { $meanDec } else { "-" }
        VsBaseline     = $speedup
        RepCheckPass   = "$repPass/$($rows.Count)"
    })
}

Write-Host "=== Aggregate Multi-Task Summary ===" -ForegroundColor Cyan
$ModeSummary | Format-Table Mode, PassedTasks, MeanDecodeTokS, VsBaseline, RepCheckPass -AutoSize

if (-not [string]::IsNullOrWhiteSpace($LogDir)) {
    $csvPath = Join-Path $LogDir "summary.csv"
    $Results | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $csvPath
    Write-Host "[bench_suite] Saved CSV summary to $csvPath" -ForegroundColor Green
}
