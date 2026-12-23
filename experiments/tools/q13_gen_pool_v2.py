"""Generate the new seated snapshot pool at 0.30 stool depth (实验结论).

Source: real m399 rollout from stand start (init_seated=False) at 0.30.
Filter per sample state: continuous sit_ok >= 1.0 s (long_sit_frames >= 50),
soft-limit margin >= 0.02 (all joints, no clamping).
Record complete replayable state incl. last_action, ref_pelvis_local, ctrl,
qacc_warmstart, delay-buffer state (4 delayed actuators).
"""
import sys, os
from pathlib import Path
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
os.chdir(REPO)
import tyro
from dataclasses import asdict
import evaluate_sit_stand as ev
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"


def main(
    checkpoint: str = M399,
    seat_depth: float = 0.30,
    seed: int = 5,
    num_envs: int = 64,
    steps: int = 1000,
    sample_every: int = 20,
    hold_frames: int = 50,
    margin_min: float = 0.02,
    out: str = "logs/stage1a/seated_snapshots_sit030_v2.npz",
):
    device = "cuda:0"
    from experiments.tools.q13_replay_check_v3 import _build_cfg, _capture_delay
    cfg = _build_cfg(checkpoint, seat_depth, seed, num_envs)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_genpool_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    robot = env.scene["robot"]
    n = num_envs
    obs, _ = wr.reset()
    lo = robot.data.soft_joint_pos_limits[..., 0]
    hi = robot.data.soft_joint_pos_limits[..., 1]
    samples = []
    since = torch.full((n,), 10 ** 6, dtype=torch.long, device=device)
    deads = 0
    for k in range(steps):
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        st = get_state(env)
        m = compute_metrics(env)
        q = robot.data.joint_pos
        margin = torch.minimum(q - lo, hi - q).min(dim=-1).values
        ok = (st.long_sit_frames >= hold_frames) & (margin >= margin_min) & (st.phase == 2)
        since += 1
        pick = ok & (since >= sample_every)
        if bool(pick.any()):
            ids = torch.nonzero(pick, as_tuple=False).flatten().tolist()
            o = env.scene.env_origins
            for i in ids:
                row = {
                    "root_rel": (robot.data.root_link_pos_w[i] - o[i]).detach().cpu().numpy().astype(np.float32),
                    "quat": robot.data.root_link_quat_w[i].detach().cpu().numpy().astype(np.float32),
                    "linvel": robot.data.root_link_lin_vel_w[i].detach().cpu().numpy().astype(np.float32),
                    "angvel": robot.data.root_link_ang_vel_w[i].detach().cpu().numpy().astype(np.float32),
                    "qpos": robot.data.joint_pos[i].detach().cpu().numpy().astype(np.float32),
                    "qvel": robot.data.joint_vel[i].detach().cpu().numpy().astype(np.float32),
                    "stool_rel": (env.scene["stool"].data.root_link_pos_w[i] - o[i]).detach().cpu().numpy().astype(np.float32),
                    "phase_time": float(st.phase_time[i]), "sit_frames": float(st.sit_frames[i]),
                    "long_sit_frames": float(st.long_sit_frames[i]),
                    "long_sit_max_frames": float(st.long_sit_max_frames[i]),
                    "pitch_ema": float(st.pitch_ema[i]),
                    "seat_contact_time": float(st.seat_contact_time[i]),
                    "time_frames": float(st.time_frames[i]),
                    "last_action": env.action_manager.action[i].detach().cpu().numpy().astype(np.float32),
                    "ref_pelvis_local": st.ref_pelvis_local[i].detach().cpu().numpy().astype(np.float32),
                    "ctrl": env.sim.data.ctrl[i].detach().cpu().numpy().astype(np.float32),
                    "qacc_warmstart": env.sim.data.qacc_warmstart[i].detach().cpu().numpy().astype(np.float32),
                }
                for di, act in enumerate(getattr(robot, "actuators", [])):
                    dbs = getattr(act, "_delay_buffers", None)
                    if not dbs:
                        continue
                    for db in dbs.values():
                        cb = db._buffer
                        if cb._buffer is not None:
                            row["delay%d_buf" % di] = cb._buffer[:, i, :].detach().cpu().numpy().astype(np.float32)  # (max_len, dim)
                        row["delay%d_ptr" % di] = float(cb._pointer)
                        row["delay%d_num_pushes" % di] = float(cb._num_pushes[i])
                        row["delay%d_lags" % di] = float(db._current_lags[i])
                        row["delay%d_step_count" % di] = float(db._step_count[i])
                        row["delay%d_phase" % di] = float(db._phase_offsets[i])
                samples.append(row)
            since[pick] = 0
        if bool(dones.any()):
            deads += int(dones.sum().item())
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
    env.close()
    # stack into pool arrays; delay buf -> (N, max_len, dim)
    pool = {}
    keys = samples[0].keys()
    for kk in keys:
        if kk.endswith("_buf"):
            pool[kk] = np.stack([s[kk] for s in samples], axis=0)  # (N, max_len, dim)
        else:
            pool[kk] = np.stack([np.asarray(s[kk], dtype=np.float32) for s in samples], axis=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **pool)
    print(json_summary(out, len(samples), deads, seat_depth))


def json_summary(out, n_samples, deads, seat_depth):
    d = np.load(out)
    return "POOL_OK n=%d deads=%d depth=%.2f keys=%s" % (n_samples, deads, seat_depth, sorted(d.files))


if __name__ == "__main__":
    tyro.cli(main)
