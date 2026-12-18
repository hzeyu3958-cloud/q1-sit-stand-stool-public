@echo off
REM Overnight fist-assist comparison launcher (idempotent).
REM Started every 15 minutes by the scheduled task Q1SitStandStage1i;
REM the shell script skips when the optimizer is already running or past 09:00.
wsl.exe -d Q1-Train --exec bash /mnt/d/WSL/run_stage1i.sh >> D:\WSL\run_stage1i_task.log 2>&1
