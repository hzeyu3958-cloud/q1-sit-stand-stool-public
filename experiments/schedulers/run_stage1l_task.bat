@echo off
REM Overnight stage-1 L optimizer launcher (idempotent).
REM Started every 15 minutes by the scheduled task Q1SitStandStage1l;
REM the shell script skips when the optimizer is already running or past 09:00.
wsl.exe -d Q1-Train --exec bash /mnt/d/WSL/run_stage1l.sh >> D:\WSL\run_stage1l_task.log 2>&1
