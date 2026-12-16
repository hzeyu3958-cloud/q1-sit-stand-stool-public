"""List registered mjlab environments (including Q1-SitStand-Stool-v0)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import tyro  # noqa: E402
from prettytable import PrettyTable  # noqa: E402

import mjlab  # noqa: E402
import mjlab.tasks  # noqa: E402, F401
import sit_stand  # noqa: E402, F401
from mjlab.tasks.registry import list_tasks  # noqa: E402


def list_environments(keyword: str | None = None) -> int:
  """List all registered environments.

  Args:
    keyword: Optional filter to only show environments containing this keyword.
  """
  table = PrettyTable(["#", "Task ID"])
  table.title = "Available Environments in mjlab"
  table.align["Task ID"] = "l"
  idx = 0
  for task_id in list_tasks():
    if keyword and keyword.lower() not in task_id.lower():
      continue
    idx += 1
    table.add_row([idx, task_id])
  print(table)
  if idx == 0:
    print(f"[INFO] No tasks matched keyword '{keyword}'")
  return idx


def main() -> None:
  tyro.cli(list_environments, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
  main()
