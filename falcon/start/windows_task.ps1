# Lets Windows start Falcon by itself on market days, or stops that.
# Used by "Start Falcon by itself.bat". It needs no administrator rights.
param(
    [Parameter(Mandatory = $true)][ValidateSet('on', 'off')][string]$Do
)
$ErrorActionPreference = 'Stop'
$name = 'Falcon AI'
$existing = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue

if ($Do -eq 'off') {
    if ($existing) {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false
        Write-Host 'Done. Windows no longer starts Falcon by itself.'
    } else {
        Write-Host 'Windows was not set to start Falcon by itself.'
    }
    exit 0
}

$root = Split-Path (Split-Path $PSScriptRoot)
$file = Join-Path $root 'Open Falcon.bat'
if (-not (Test-Path -LiteralPath $file)) { throw "Not found: $file" }

# 8:00 in India leaves time for missing price history before the market opens at 9:15.
$india = [TimeZoneInfo]::FindSystemTimeZoneById('India Standard Time')
$morning = [DateTime]::SpecifyKind([DateTime]::Today.AddHours(8), 'Unspecified')
$local = [TimeZoneInfo]::ConvertTime($morning, $india, [TimeZoneInfo]::Local)

$action = New-ScheduledTaskAction -Execute $env:ComSpec `
    -Argument "/c `"`"$file`" --unattended`"" -WorkingDirectory $root
$days = 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $local
# StartWhenAvailable: if the computer was off at 8:00, Falcon starts as soon as it is on.
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Description 'Starts Falcon AI (paper trading) before the market opens.' -Force | Out-Null

# Without this, Windows may ignore the timer that wakes the computer, mostly on battery.
powercfg /setacvalueindex SCHEME_CURRENT SUB_SLEEP RTCWAKE 1
$allowed = $LASTEXITCODE -eq 0
powercfg /setdcvalueindex SCHEME_CURRENT SUB_SLEEP RTCWAKE 1
$allowed = $allowed -and ($LASTEXITCODE -eq 0)
powercfg /setactive SCHEME_CURRENT
if (-not $allowed) {
    Write-Host 'PROBLEM: please allow "wake timers" in the Windows power options yourself.'
}

Write-Host "Done. Windows starts Falcon at $($local.ToString('HH:mm')) from Monday to Friday."
Write-Host ''
Write-Host 'In the evening, leave the laptop:'
Write-Host '  - with the lid open, and plugged in if you can. A battery may be empty before the'
Write-Host '    market closes; Falcon writes to you when it gets low'
Write-Host '  - asleep, not shut down, and signed in (a locked screen is fine)'
Write-Host 'With Telegram set up, Falcon writes to you each morning when it works.'
Write-Host 'No message by 9:45 on a market day means that it did not start.'
exit 0
