"""Render full-chain episodes for a rise checkpoint (m399 sit -> 15 s filtered
sit_ok -> rise policy) with rgb_array frames -> mp4.

Usage:
  python experiments/tools/q13_render_fullchain.py --rise-ckpt .../model_1314.pt \
      --seed 5 --out eval_outputs/render_DP1b/model_1314_s5.mp4
"""
import sys, os, json
from pathlib import Path
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, REPO + "/experiments/tools")
os.chdir(REPO)

import tyro
from dataclasses import asdict
import evaluate_sit_stand as ev
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics
import sit_stand.mdp.state as _stmod
from q13_fullchain_baseline import build_cfg, load_m399_policy, SEQ_S, CK1245


def main(seed: int = 5, episode_length_s: float = 30.0, out: str = "",
         rise_ckpt: str = "", frame_every: int = 2, support_filter: bool = True,
         stool_dx: float = 0.0, stool_z: float = 0.0, friction: float = -1.0,
         lag: int = -1):
    device = "cuda:0"
    _stmod.SUPPORT_FILTER_ENABLED = bool(support_filter)
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    cfg = build_cfg(1, seed, episode_length_s)
    p1, dummy_env, dummy_wr, _r1 = load_m399_policy(device)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
    wr = RslRlVecEnvWrapper(env)
    tmp = Path(out).parent / "_runner_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    runner2 = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(tmp), device)
    runner2.load(rise_ckpt if rise_ckpt else CK1245)
    p2 = runner2.alg.get_policy(); p2.eval()
    if stool_dx != 0.0 or stool_z != 0.0 or friction >= 0.0 or lag >= 0:
        rc = env.event_manager.get_term_cfg("reset_sit_stand")
        rc.params["stool_dx"] = (float(stool_dx),) * 2
        rc.params["stool_dy"] = (0.0, 0.0)
        rc.params["stool_z"] = (float(stool_z),) * 2
        if friction >= 0.0:
            fc = env.event_manager.get_term_cfg("seat_friction")
            fc.params["ranges"] = (float(friction),) * 2
        if lag >= 0:
            from q13_batch_probe import fix_lag
            fix_lag(env, int(lag))

    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()

    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    seq_frames = int(round(SEQ_S / dt))
    handed = False
    handoff_t = None
    success_t = None
    stand_run = 0
    stand_max = 0
    frames = []
    phase_names = ["stand_init", "squat", "sit", "rise", "stand_final"]
    timeline = []
    term_reason = "running"
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    final = {}

    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
            a2 = p2(obs)
        a = a2 if handed else a1
        obs, rew, dones, _ = wr.step(a)
        st = get_state(env)
        m = compute_metrics(env)
        if handed:
            if bool(m["stand_ok"][0]):
                stand_run += 1
                stand_max = max(stand_max, stand_run)
            else:
                stand_run = 0
        if not handed and int(st.long_sit_frames[0]) >= seq_frames:
            handed = True
            handoff_t = round(t, 2)
            st.go[:] = True
            st.rise_frames[:] = 0
            env.observation_manager._obs_buffer = None
            obs = wr.get_observations()
        if success_t is None and bool(st.success[0]):
            success_t = round(t, 2)
        ph = int(st.phase[0])
        if not timeline or timeline[-1]["phase"] != ph:
            timeline.append({"time": round(t, 2), "phase": ph, "name": phase_names[ph]})
        if k % frame_every == 0:
            frames.append(np.asarray(env.render()))
        if bool(dones[0]):
            for nm in tn:
                try:
                    if bool(tm.get_term(nm)[0]):
                        term_reason = nm
                        break
                except Exception:
                    continue
            final = {
                "term_reason": term_reason, "final_t": round(t, 2),
                "final_stand_ok": bool(m["stand_ok"][0]),
                "final_seat_contact": bool(m["seat_contact"][0]),
                "final_left_seat": bool(st.left_seat[0]),
                "final_pelvis_z": round(float(m["pelvis_z"][0]), 4),
                "final_phase": int(st.phase[0]),
            }
            break

    import imageio.v2 as imageio
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(1.0 / dt / max(1, frame_every)))
    w = imageio.get_writer(out, fps=fps, macro_block_size=1)
    for fr in frames:
        w.append_data(fr)
    w.close()
    summary = {
        "checkpoint": rise_ckpt, "video": out, "seed": seed,
        "support_filter": bool(support_filter),
        "stool_dx": stool_dx, "stool_z": stool_z, "friction": friction, "lag": lag,
        "frames": len(frames), "fps": fps,
        "duration_s": round(len(frames) * frame_every * dt, 2),
        "handoff_t": handoff_t, "success_t": success_t,
        "post_go_max_stand_ok_frames": stand_max,
        "post_go_max_stand_ok_s": round(stand_max * dt, 3),
        "phase_timeline": timeline,
        **final,
    }
    Path(out).with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[render]", json.dumps(summary))
    env.close()
    try:
        dummy_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
