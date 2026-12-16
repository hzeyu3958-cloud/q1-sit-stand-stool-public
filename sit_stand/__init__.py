"""Q1-SitStand-Stool-v0: independent sit-on-stool-and-stand-up RL task for Q1.

Importing this package registers the task in the mjlab registry.
"""

from sit_stand.registration import (
  FIST_TASK_ID,
  TASK_ID,
  register_sit_stand_task,
)

register_sit_stand_task()

__all__ = ["FIST_TASK_ID", "TASK_ID", "register_sit_stand_task"]
