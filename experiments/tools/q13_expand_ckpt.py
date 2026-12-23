"""Expand model_1245 checkpoint obs dims for rise13 (go_signal appended last).

actor: 95 -> 96, critic: 99 -> 100. Zero-pads mlp.0.weight columns and the
optimizer Adam moments; obs normalizer gets mean 0 / var 1 / std 1 on the
new column (实验结论: fixed normalization for the go feature).
"""
import torch
from pathlib import Path

SRC = Path("/root/q1-training/q1-sit-stand-stool/logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt")
DST = SRC.parent / "model_1245_go.pt"

ck = torch.load(SRC, map_location="cpu", weights_only=False)

def expand_tensor(name, t):
  if not hasattr(t, "shape") or t.dim() == 0:
    return t
  if "obs_normalizer" in name and name.endswith("_mean") and t.shape[-1] in (95, 99):
    new_dim = t.shape[-1] + 1
    pad = torch.zeros(*t.shape[:-1], new_dim - t.shape[-1], dtype=t.dtype)
    return torch.cat([t, pad], dim=-1)
  if "obs_normalizer" in name and (name.endswith("_var") or name.endswith("_std")) and t.shape[-1] in (95, 99):
    new_dim = t.shape[-1] + 1
    pad = torch.ones(*t.shape[:-1], new_dim - t.shape[-1], dtype=t.dtype)
    return torch.cat([t, pad], dim=-1)
  if t.dim() == 2 and t.shape[-1] in (95, 99):
    new_dim = t.shape[-1] + 1
    pad = torch.zeros(t.shape[0], new_dim - t.shape[-1], dtype=t.dtype)
    return torch.cat([t, pad], dim=-1)
  return t

n_changed = 0
for section in ("actor_state_dict", "critic_state_dict"):
  sd = ck[section]
  for k in list(sd.keys()):
    nt = expand_tensor(k, sd[k])
    if nt is not sd[k]:
      sd[k] = nt
      n_changed += 1
      print(f"{section}: {k} {tuple(sd[k].shape)}")

opt = ck.get("optimizer_state_dict")
if opt and "state" in opt:
  for pid, p in opt["state"].items():
    for k in list(p.keys()):
      v = p[k]
      if hasattr(v, "shape") and v.dim() == 2 and v.shape[-1] in (95, 99):
        new_dim = v.shape[-1] + 1
        pad = torch.zeros(v.shape[0], new_dim - v.shape[-1], dtype=v.dtype)
        p[k] = torch.cat([v, pad], dim=-1)
        n_changed += 1
        print(f"optimizer[{pid}].{k} -> {tuple(p[k].shape)}")

torch.save(ck, DST)
print(f"saved {DST} (changed {n_changed} tensors)")
