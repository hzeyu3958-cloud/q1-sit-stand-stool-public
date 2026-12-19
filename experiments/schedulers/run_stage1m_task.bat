@echo off
REM Stage-1 M overnight optimizer: keep the WSL optimizer alive until 09:00.
wsl.exe -d Q1-Train --exec bash -lc "/mnt/d/WSL/run_stage1m.sh" >> D:\WSL\run_stage1m_task.log 2>&1
