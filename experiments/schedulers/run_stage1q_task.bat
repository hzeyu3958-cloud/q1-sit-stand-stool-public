@echo off
REM Stage-1 Q optimizer: keep the WSL optimizer alive (21:35 -> 09:00).
wsl.exe -d Q1-Train --exec bash -lc "/mnt/d/WSL/run_stage1q.sh" >> D:\WSL\run_stage1q_task.log 2>&1
