@echo off
REM Stage-1 O optimizer: keep the WSL optimizer alive until 21:00.
wsl.exe -d Q1-Train --exec bash -lc "/mnt/d/WSL/run_stage1p.sh" >> D:\WSL\run_stage1p_task.log 2>&1
