@echo off
REM Stage-1 N optimizer: keep the WSL optimizer alive until 20:00.
wsl.exe -d Q1-Train --exec bash -lc "/mnt/d/WSL/run_stage1n.sh" >> D:\WSL\run_stage1n_task.log 2>&1
