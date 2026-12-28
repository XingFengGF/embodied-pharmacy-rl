# Live training monitor for medicine_yolo (ASCII-only, PowerShell 5.1 compatible)
param(
    [int]$IntervalSec = 5,
    [string]$DatasetYaml = '',
    [string]$DefaultCkptDir = ''
)

$ErrorActionPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
$StatusFile = Join-Path $Root 'runtime\status.json'
$LogDir = Join-Path $Root 'results\logs'
$CkptDir = Join-Path $Root 'models\checkpoints'

function Format-Size([double]$Bytes) {
    if ($Bytes -ge 1GB) { return ('{0:N2} GB' -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ('{0:N1} MB' -f ($Bytes / 1MB)) }
    return ('{0:N0} KB' -f ($Bytes / 1KB))
}

function Format-Duration([double]$Seconds) {
    if ($Seconds -lt 0) { $Seconds = 0 }
    $ts = [TimeSpan]::FromSeconds($Seconds)
    if ($ts.TotalHours -ge 1) { return ('{0:N0}h{1:D2}m' -f [math]::Floor($ts.TotalHours), $ts.Minutes) }
    if ($ts.TotalMinutes -ge 1) { return ('{0:N0}m{1:D2}s' -f [math]::Floor($ts.TotalMinutes), $ts.Seconds) }
    return ('{0:N0}s' -f $ts.TotalSeconds)
}

function Get-Field($Obj, [string]$Name) {
    if ($null -eq $Obj) { return $null }
    $prop = $Obj.PSObject.Properties[$Name]
    if ($prop) { return $prop.Value }
    return $null
}

function Test-ProcessAlive([int]$ProcId) {
    if ($ProcId -le 0) { return $false }
    return [bool](Get-Process -Id $ProcId -ErrorAction SilentlyContinue)
}

function Get-CleanLogTail([string]$Path, [int]$MaxLines) {
    $fs = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
    $sr = New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)
    $raw = $sr.ReadToEnd()
    $sr.Close()
    $fs.Close()
    $esc = [char]27
    $clean = $raw -replace ([regex]::Escape($esc) + '\[[0-9;?]*[A-Za-z]'), ''
    $clean = $clean -replace "`r", "`n"
    $lines = @($clean -split "`n" | Where-Object { $_.Trim() -ne '' } | Select-Object -Last $MaxLines)
    return $lines
}

Write-Host 'Medicine YOLO live monitor | Ctrl+C to exit monitor only' -ForegroundColor Cyan
Write-Host ("Refresh: {0}s | Pause: 02_pause_training.bat | Start: matching start bat" -f $IntervalSec) -ForegroundColor DarkGray

while ($true) {
    Clear-Host
    $now = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
    Write-Host ("  MEDICINE YOLO TRAINING MONITOR     {0}" -f $now) -ForegroundColor Cyan
    Write-Host ('=' * 78) -ForegroundColor DarkCyan

    $st = $null
    if (Test-Path $StatusFile) {
        try {
            $st = Get-Content -Path $StatusFile -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch {
            Write-Host '[WARN] status.json parse failed, retrying.' -ForegroundColor Yellow
        }
    }

    $newMode = ($DatasetYaml -ne '')
    $isNewRun = $true
    if ($newMode -and $st -and ([string]$st.run_name -notlike 'pharmacy_*')) { $isNewRun = $false }
    if ($newMode -and -not $st) { $isNewRun = $false }

    $stateText = ''
    if (-not $isNewRun) {
        Write-Host '[WAIT] 2000-image training has not started yet.' -ForegroundColor Yellow
        Write-Host '       Double-click the 2000-image training bat first, then keep this monitor open.' -ForegroundColor Gray
        if ($st) {
            Write-Host ("       runtime/status.json still belongs to old run: {0} ({1})" -f $st.run_name, $st.state) -ForegroundColor DarkGray
        }
    } elseif (-not $st) {
        Write-Host '[IDLE] No training status yet.' -ForegroundColor Yellow
        Write-Host 'Run the training bat to start or resume.' -ForegroundColor Gray
    } else {
        $alive = Test-ProcessAlive ([int](Get-Field $st 'pid'))
        $stateMap = @{
            'running'  = 'RUNNING'
            'pausing'  = 'PAUSING'
            'paused'   = 'PAUSED'
            'finished' = 'FINISHED'
            'error'    = 'ERROR'
        }
        $stateText = $stateMap[[string]$st.state]
        if (-not $stateText) { $stateText = [string]$st.state }
        $color = 'Green'
        if ($st.state -eq 'error') { $color = 'Red' }
        elseif ($st.state -eq 'paused' -or $st.state -eq 'pausing') { $color = 'Yellow' }
        Write-Host ("  State: {0}   |   Process: {1} (PID {2})" -f $stateText, $(if($alive){'ALIVE'}else{'NOT RUNNING'}), (Get-Field $st 'pid')) -ForegroundColor $color
        Write-Host ("  Model: {0}   |   epochs: {1}   |   imgsz: {2}   |   seed: {3}" -f (Get-Field $st 'model'), (Get-Field $st 'epochs'), (Get-Field $st 'imgsz'), (Get-Field $st 'seed'))
        Write-Host ("  Weights: {0}" -f (Get-Field $st 'weights'))
        Write-Host ("  Resuming: {0}   |   Updated: {1}" -f (Get-Field $st 'resuming'), (Get-Field $st 'updated_at'))

        $epoch = 0
        $ev = Get-Field $st 'current_epoch'
        if ($null -ne $ev) { $epoch = [int]$ev }
        $total = 0
        $tv = Get-Field $st 'epochs'
        if ($null -ne $tv) { $total = [int]$tv }

        $overall = -1.0
        $ov = Get-Field $st 'overall_pct'
        if ($null -ne $ov) { $overall = [double]$ov }
        elseif ($total -gt 0) { $overall = 100.0 * $epoch / $total }
        if ($overall -lt 0) { $overall = 0.0 }
        if ($overall -gt 100) { $overall = 100.0 }
        $filled = [int][math]::Floor(40.0 * $overall / 100.0)
        if ($filled -lt 0) { $filled = 0 }
        if ($filled -gt 40) { $filled = 40 }
        $bar = ('#' * $filled) + ('.' * (40 - $filled))
        Write-Host ("  Overall: [{0}] {1:N1}%   (epochs done {2}/{3})" -f $bar, $overall, $epoch, $total) -ForegroundColor Cyan

        $liveEpoch = 0
        $lev = Get-Field $st 'live_epoch'
        if ($null -ne $lev) { $liveEpoch = [int]$lev }
        $liveBatch = 0
        $lbv = Get-Field $st 'batch'
        if ($null -ne $lbv) { $liveBatch = [int]$lbv }
        $liveNb = 0
        $lnb = Get-Field $st 'nb'
        if ($null -ne $lnb) { $liveNb = [int]$lnb }

        if ($stateText -eq 'RUNNING' -and $liveEpoch -gt 0 -and $liveNb -gt 0) {
            $epochPct = 100.0 * $liveBatch / $liveNb
            $epv = Get-Field $st 'epoch_pct'
            if ($null -ne $epv) { $epochPct = [double]$epv }
            if ($epochPct -gt 100) { $epochPct = 100.0 }
            $ef = [int][math]::Floor(30.0 * $epochPct / 100.0)
            if ($ef -lt 0) { $ef = 0 }
            if ($ef -gt 30) { $ef = 30 }
            $ebar = ('#' * $ef) + ('.' * (30 - $ef))
            $speedText = ''
            $sv = Get-Field $st 'batch_speed'
            if ($null -ne $sv) { $speedText = ('{0:N2} batch/s' -f [double]$sv) }
            Write-Host ("  Epoch {0}/{1}: [{2}] {3}/{4} batches ({5:N1}%)  {6}" -f $liveEpoch, $total, $ebar, $liveBatch, $liveNb, $epochPct, $speedText) -ForegroundColor Cyan
            $etaE = Get-Field $st 'eta_epoch_sec'
            $etaT = Get-Field $st 'eta_total_sec'
            $elv = Get-Field $st 'elapsed_sec'
            $parts = @()
            if ($null -ne $etaE) { $parts += ('ETA epoch ' + (Format-Duration ([double]$etaE))) }
            if ($null -ne $etaT) { $parts += ('ETA total ' + (Format-Duration ([double]$etaT))) }
            if ($null -ne $elv) { $parts += ('elapsed ' + (Format-Duration ([double]$elv))) }
            if ($parts.Count -gt 0) {
                Write-Host ("    " + ($parts -join '  |  ')) -ForegroundColor DarkGray
            }
        } elseif ($stateText -eq 'RUNNING' -and $null -eq (Get-Field $st 'overall_pct')) {
            Write-Host '  Live batch progress not reported by this process.' -ForegroundColor Yellow
            Write-Host '  Restart the training bat once to enable per-batch progress.' -ForegroundColor Yellow
        }

        $bf = Get-Field $st 'best_fitness'
        if ($null -ne $bf) {
            Write-Host ("  best fitness: {0:N4}" -f [double]$bf)
        }
        $envObj = Get-Field $st 'env'
        if ($envObj) {
            Write-Host ("  Env: torch {0} | cuda {1} | GPU {2} | ultralytics {3}" -f $envObj.torch, $envObj.cuda_compiled, $envObj.gpu, $envObj.ultralytics) -ForegroundColor DarkGray
        }
        if ($st.error) {
            Write-Host ("  Error: {0}" -f $st.error) -ForegroundColor Red
        }
    }

    Write-Host ''
    Write-Host '--- GPU ---' -ForegroundColor DarkCyan
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>$null
    if ($gpu) { Write-Host $gpu } else { Write-Host 'No NVIDIA GPU detected (nvidia-smi unavailable)' -ForegroundColor DarkGray }

    Write-Host ''
    Write-Host '--- Checkpoints ---' -ForegroundColor DarkCyan
    $activeCkptDir = $CkptDir
    if ($DefaultCkptDir -and ($newMode -or (Test-Path $DefaultCkptDir))) { $activeCkptDir = $DefaultCkptDir }
    if ($isNewRun -and $st) {
        $ck = Get-Field $st 'ckpt_dir'
        if ($ck -and (Test-Path ([string]$ck))) { $activeCkptDir = [string]$ck }
    }
    foreach ($name in @('best.pt', 'last.pt')) {
        $p = Join-Path $activeCkptDir $name
        if (Test-Path $p) {
            $f = Get-Item $p
            Write-Host ("  {0,-10} {1,12}   {2}" -f $name, (Format-Size $f.Length), $f.LastWriteTime.ToString('HH:mm:ss'))
        } else {
            Write-Host ("  {0,-10} (none yet)" -f $name) -ForegroundColor DarkGray
        }
    }

    Write-Host ''
    Write-Host '--- Validation metrics (latest epoch) ---' -ForegroundColor DarkCyan
    $metrics = $null
    if ($isNewRun -and $st) { $metrics = Get-Field $st 'metrics' }
    if ($metrics) {
        $pVal = Get-Field $metrics 'metrics/precision(B)'
        $rVal = Get-Field $metrics 'metrics/recall(B)'
        $m50 = Get-Field $metrics 'metrics/mAP50(B)'
        $m95 = Get-Field $metrics 'metrics/mAP50-95(B)'
        if ($null -ne $m50) {
            Write-Host ("  Precision: {0:N4}   Recall: {1:N4}" -f [double]$pVal, [double]$rVal) -ForegroundColor Green
            Write-Host ("  mAP50: {0:N4}   mAP50-95: {1:N4}" -f [double]$m50, [double]$m95) -ForegroundColor Green
        }
        $vb = Get-Field $metrics 'val/box_loss'
        if ($null -ne $vb) {
            $vc = Get-Field $metrics 'val/cls_loss'
            $vd = Get-Field $metrics 'val/dfl_loss'
            Write-Host ("  val loss: box {0:N4} | cls {1:N4} | dfl {2:N4}" -f [double]$vb, [double]$vc, [double]$vd) -ForegroundColor DarkGray
        }
    } else {
        Write-Host '  (no validation result yet, waiting for first epoch)' -ForegroundColor DarkGray
    }

    Write-Host ''
    Write-Host '--- Epoch history (results.csv) ---' -ForegroundColor DarkCyan
    $csvPath = $null
    if ($isNewRun -and $st) {
        $rd = Get-Field $st 'run_dir'
        if ($rd) { $csvPath = Join-Path ([string]$rd) 'results.csv' }
    }
    if (-not $csvPath -or -not (Test-Path $csvPath)) {
        $cand = Join-Path $LogDir 'pharmacy_2000\results.csv'
        if ($newMode -and (Test-Path $cand)) { $csvPath = $cand }
    }
    if ($csvPath -and (Test-Path $csvPath)) {
        try {
            $rows = @(Import-Csv -Path $csvPath)
            if ($rows.Count -gt 0) {
                $hdr = @{}
                foreach ($name in $rows[0].PSObject.Properties.Name) { $hdr[$name.Trim()] = $name }
                Write-Host ("  {0,4}  {1,8}  {2,7}  {3,7}  {4,7}  {5,9}" -f 'ep', 'time_s', 'P', 'R', 'mAP50', 'mAP50-95') -ForegroundColor DarkGray
                foreach ($r in ($rows | Select-Object -Last 5)) {
                    $vals = @()
                    foreach ($k in @('epoch', 'time', 'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)')) {
                        if ($hdr.ContainsKey($k)) {
                            $v = [string]$r.($hdr[$k])
                            if ($v.Length -gt 7 -and $k -ne 'epoch' -and $k -ne 'time') { $v = $v.Substring(0, 7) }
                            $vals += $v.Trim()
                        } else { $vals += '-' }
                    }
                    Write-Host ("  {0,4}  {1,8}  {2,7}  {3,7}  {4,7}  {5,9}" -f $vals[0], $vals[1], $vals[2], $vals[3], $vals[4], $vals[5])
                }
            } else {
                Write-Host '  (no epochs completed yet)' -ForegroundColor DarkGray
            }
        } catch {
            Write-Host '  (results.csv not readable yet)' -ForegroundColor DarkGray
        }
    } else {
        Write-Host '  (no results.csv yet)' -ForegroundColor DarkGray
    }

    Write-Host ''
    Write-Host '--- Dataset images ---' -ForegroundColor DarkCyan
    $datasetRoot = $Root
    $dataYamlToUse = ''
    if ($newMode) { $dataYamlToUse = $DatasetYaml }
    elseif ($st -and (Get-Field $st 'data')) { $dataYamlToUse = [string](Get-Field $st 'data') }
    if ($dataYamlToUse -and (Test-Path $dataYamlToUse)) {
        try {
            $dy = Get-Content -Path $dataYamlToUse -Raw -Encoding UTF8
            if ($dy -match '(?m)^\s*pat<LOCAL_PATH>)\s*$') {
                $p = $Matches[1].Trim().Trim('"').Trim("'")
                if ($p -and (Test-Path $p)) { $datasetRoot = $p }
            }
        } catch { }
    }
    foreach ($split in @('train', 'val', 'test')) {
        $d = Join-Path $datasetRoot ("images\{0}" -f $split)
        $cnt = 0
        if (Test-Path $d) { $cnt = (Get-ChildItem -Path $d -Recurse -File -Include *.jpg,*.jpeg,*.png | Measure-Object).Count }
        Write-Host ("  {0,-6}: {1}" -f $split, $cnt)
    }

    Write-Host ''
    Write-Host '--- Recent log ---' -ForegroundColor DarkCyan
    $logToRead = $null
    if ($newMode -and -not $isNewRun) {
        $newLog = Join-Path $LogDir 'pharmacy_2000.log'
        if (Test-Path $newLog) { $logToRead = $newLog }
    } elseif ($isNewRun -and $st -and (Get-Field $st 'log_file') -and (Test-Path ([string](Get-Field $st 'log_file')))) {
        $logToRead = [string](Get-Field $st 'log_file')
    } elseif (-not $newMode) {
        $latest = Get-ChildItem -Path $LogDir -Filter '*.log' -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($latest) { $logToRead = $latest.FullName }
    }
    if ($logToRead) {
        Write-Host ("  [{0}]" -f $logToRead) -ForegroundColor DarkGray
        try {
            $tail = Get-CleanLogTail -Path $logToRead -MaxLines 8
            if ($tail.Count -eq 0) {
                Write-Host '  (log empty)' -ForegroundColor DarkGray
            } else {
                foreach ($ln in $tail) {
                    $show = $ln
                    if ($show.Length -gt 140) { $show = $show.Substring(0, 140) + '...' }
                    Write-Host ("  {0}" -f $show)
                }
            }
        } catch {
            Write-Host '  (log is busy, retrying next refresh)' -ForegroundColor DarkGray
        }
    } else {
        Write-Host '  (no log yet)' -ForegroundColor DarkGray
    }

    Write-Host ''
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
    Write-Host 'Ctrl+C exits the monitor only (training keeps running)' -ForegroundColor DarkGray
    Start-Sleep -Seconds $IntervalSec
}
