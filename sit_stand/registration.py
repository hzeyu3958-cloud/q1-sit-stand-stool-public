"""Task registration for Q1-SitStand-Stool-v0."""

from __future__ import annotations

from mjlab.tasks.registry import list_tasks, register_mjlab_task

from sit_stand.config import (
  make_sit_stand_env_cfg,
  make_sit_stand_ppo_runner_cfg,
)

TASK_ID = "Q1-SitStand-Stool-v0"
FIST_TASK_ID = "Q1-SitStand-Stool-FistAssist-v0"
"""Switchable double-fist support trial (not the main task)."""


def register_sit_stand_task() -> None:
  """Register Q1-SitStand-Stool-v0 and its fist-assist trial variant."""
  tasks = list_tasks()
  if TASK_ID not in tasks:
    register_mjlab_task(
      task_id=TASK_ID,
      env_cfg=make_sit_stand_env_cfg("randomized", play=False),
      play_env_cfg=make_sit_stand_env_cfg("randomized", play=True),
      rl_cfg=make_sit_stand_ppo_runner_cfg(),
      runner_cls=None,  # default MjlabOnPolicyRunner
    )
  if FIST_TASK_ID not in tasks:
    register_mjlab_task(
      task_id=FIST_TASK_ID,
      env_cfg=make_sit_stand_env_cfg(
        "randomized", play=False, fist_assist=True
      ),
      play_env_cfg=make_sit_stand_env_cfg(
        "randomized", play=True, fist_assist=True
      ),
      rl_cfg=make_sit_stand_ppo_runner_cfg(),
      runner_cls=None,
    )
