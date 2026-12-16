#!/usr/bin/env python
"""Export the Q1-SitStand-Stool-v0 policy to ONNX and compare PyTorch vs ONNX.

  python scripts/export_onnx.py --checkpoint logs/.../model_100.pt \
      --out-dir onnx_export --num-obs 128 --atol 1e-4

Only the sit-stand task policy is exported (86-dim actor observation).
The same fixed observations are fed to the PyTorch policy and the ONNX
runtime; outputs must be finite and within the given tolerance.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from sit_stand.config import SitStandEnvCfg  # noqa: E402


@dataclass
class ExportArgs:
  checkpoint: str
  out_dir: str = "onnx_export"
  num_obs: int = 128
  seed: int = 0
  atol: float = 1e-4
  task_id: str = "Q1-SitStand-Stool-v0"


def main() -> None:
  args = tyro.cli(ExportArgs)
  out_dir = Path(args.out_dir)
  if not out_dir.is_absolute():
    out_dir = ROOT / out_dir
  out_dir.mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(args.task_id)
  assert isinstance(cfg, SitStandEnvCfg)
  cfg.scene.num_envs = 1
  cfg.auto_reset = True
  cfg.seed = args.seed
  for group in cfg.observations.values():
    group.enable_corruption = False

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  agent_cfg = load_rl_cfg(args.task_id)
  runner = MjlabOnPolicyRunner(
    env_wrapped, asdict(agent_cfg), str(out_dir / "_runner_tmp"), device
  )
  runner.load(args.checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()
  obs_dim = int(policy.obs_dim)
  act_dim = int(env.action_manager.total_action_dim)

  # Export through the runner helper (it names inputs/outputs correctly).
  runner.export_policy_to_onnx(str(out_dir), "policy.onnx")
  onnx_path = out_dir / "policy.onnx"
  import onnx

  onnx.checker.check_model(str(onnx_path))

  # Collect fixed observations from random-action rollouts.
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  obs_list = []
  while sum(o.shape[0] for o in obs_list) < args.num_obs:
    obs, _ = env_wrapped.reset()
    for _ in range(40):
      obs_list.append(obs["actor"].detach().cpu().clone())
      if sum(o.shape[0] for o in obs_list) >= args.num_obs:
        break
      act = torch.empty((1, act_dim), device=env.device).uniform_(-1.0, 1.0)
      obs, _, _, _ = env_wrapped.step(act)
  x = torch.cat(obs_list, dim=0)[: args.num_obs].to(torch.float32)
  np.save(out_dir / "fixed_obs.npy", x.numpy())

  with torch.no_grad():
    td = TensorDict({"actor": x.to(device)}, batch_size=[x.shape[0]])
    out_torch = policy(td).detach().cpu().numpy()

  import onnxruntime as ort

  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  in_name = sess.get_inputs()[0].name
  out_names = [o.name for o in sess.get_outputs()]
  # Exported with fixed batch size 1 (dynamic_axes={}); feed samples one by one.
  outs = [
    sess.run(None, {in_name: x[i : i + 1].numpy()})[0] for i in range(x.shape[0])
  ]
  out_onnx = np.concatenate(outs, axis=0)

  err = np.abs(out_torch - out_onnx)
  finite_ok = bool(np.isfinite(out_torch).all() and np.isfinite(out_onnx).all())
  report = {
    "checkpoint": args.checkpoint,
    "onnx_path": str(onnx_path),
    "obs_dim": obs_dim,
    "action_dim": act_dim,
    "onnx_input_name": in_name,
    "onnx_output_names": out_names,
    "num_fixed_obs": int(x.shape[0]),
    "max_abs_error": float(err.max()),
    "mean_abs_error": float(err.mean()),
    "atol": args.atol,
    "allclose": bool(np.allclose(out_torch, out_onnx, atol=args.atol, rtol=0.0)),
    "finite_ok": finite_ok,
    "passed": bool(
      np.allclose(out_torch, out_onnx, atol=args.atol, rtol=0.0) and finite_ok
    ),
  }
  (out_dir / "onnx_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  print(json.dumps(report, indent=2, ensure_ascii=False))
  env.close()
  if not report["passed"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
