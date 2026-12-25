"""Open-loop replay check of the online causal support_frac filter
(实验结论 2026-12-25 00:25: "重算过门 -> 开环回放 -> 两条都过再开训").

Pass 1 (record): m399 sits 30 s in the patched env; record raw support_frac &
other sit_ok sub-conditions, the action sequence, online sit_ok/long_sit_frames
per step and dead steps.  Offline filtered criterion is computed from the raw
recorded arrays (support_ok_filtered(sf) & other_ok, longest run >= 750).

Pass 2 (replay): fresh env, same seed, feed the recorded actions OPEN-LOOP
(no policy), record online sit_ok / long_sit_frames again.

Checks reported:
  - online arrival (long_sit_frames>=750) in pass 1 and pass 2 vs offline
    arrival, per env and as counts
  - frame-by-frame agreement of online sit_ok vs offline sit_ok_filt
  - pass1-online vs pass2-online agreement (trajectory replayability)
  - sf_hist buffer == all False right after reset (per-env reset clears it)
"""
import sys, os, json
from pathlib import Path
import numpy as np
import torch
import tyro

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
os.chdir(REPO)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from sit_stand.mdp.state import get_state, compute_metrics
from experiments.tools.q13_fullchain_baseline import build_cfg, load_m399_policy
from experiments.tools.q13_filter_recheck import support_ok_filtered, longest_run


def run_pass(n, seed, steps, p1=None, actions=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cfg = build_cfg(n, seed, 30.0)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    obs, _ = wr.reset()
    st = get_state(env)
    hist_after_reset = int(st.sf_hist.sum())
    st.go[:] = False; st.go_frames[:] = 10 ** 9; st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    th = cfg.thresholds
    T = steps
    SF = np.zeros((T, n), dtype=np.float32)
    SEAT = np.zeros((T, n), dtype=bool)
    FEET = np.zeros((T, n), dtype=bool)
    TILT = np.zeros((T, n), dtype=np.float32)
    DXY = np.zeros((T, n), dtype=np.float32)
    PEN = np.zeros((T, n), dtype=np.float32)
    SIT = np.zeros((T, n), dtype=bool)
    LONG = np.zeros((T, n), dtype=np.int32)
    ACT = [] if actions is None else None
    dead_step = np.full(n, T, dtype=np.int64)
    done_mask = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    for k in range(T):
        if actions is None:
            with torch.no_grad():
                a = p1({"actor": obs["actor"][:, :94]})
        else:
            a = torch.from_numpy(actions[k]).to("cuda:0")
        if ACT is not None:
            ACT.append(a.detach().cpu().numpy().astype(np.float32).copy())
        obs, _, dones, _ = wr.step(a)
        m = compute_metrics(env)
        st = get_state(env)
        SF[k] = m["support_frac"].float().cpu().numpy()
        SEAT[k] = m["seat_contact"].bool().cpu().numpy()
        FEET[k] = m["both_feet"].bool().cpu().numpy()
        TILT[k] = m["torso_tilt"].float().cpu().numpy()
        DXY[k] = m["dxy"].float().cpu().numpy()
        PEN[k] = m["seat_penetration"].float().cpu().numpy()
        SIT[k] = m["sit_ok"].bool().cpu().numpy()
        LONG[k] = st.long_sit_frames.cpu().numpy()
        done = dones.bool()
        fresh = done & ~done_mask
        if bool(fresh.any()):
            for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                dead_step[i] = k
            done_mask = done_mask | done
            env.reset(env_ids=torch.nonzero(done, as_tuple=False).flatten())
            obs = wr.get_observations()
    # buffer-cleared-after-reset check: reset all and read sf_hist
    env.reset(env_ids=torch.arange(n, device="cuda:0"))
    hist_after_manual_reset = int(get_state(env).sf_hist.sum())
    env.close()
    out = dict(SF=SF, SEAT=SEAT, FEET=FEET, TILT=TILT, DXY=DXY, PEN=PEN,
               SIT=SIT, LONG=LONG, ACT=np.stack(ACT) if ACT is not None else None,
               dead_step=dead_step, hist_after_reset=hist_after_reset,
               hist_after_manual_reset=hist_after_manual_reset,
               th=dict(sf_min=float(th.support_frac_min), tilt=float(th.sit_tilt_max),
                       dxy=float(th.sit_xy_max), pen=float(th.max_seat_penetration)))
    return out


def offline_from(out):
    T, n = out["SF"].shape
    alive = np.arange(T)[:, None] < out["dead_step"][None, :]
    th = out["th"]
    seat = out["SEAT"] & alive
    feet = out["FEET"] & alive
    tilt_ok = (out["TILT"] < th["tilt"]) & alive
    dxy_ok = (out["DXY"] < th["dxy"]) & alive
    pen_ok = (out["PEN"] <= th["pen"]) & alive
    other_ok = seat & feet & tilt_ok & dxy_ok & pen_ok
    sf = np.where(alive, out["SF"], 0.0)
    sf_filt = support_ok_filtered(sf, thr=th["sf_min"], win=5) & alive
    sit_filt = sf_filt & other_ok
    runs = longest_run(sit_filt)
    return dict(sit_filt=sit_filt, other_ok=other_ok, runs=runs,
                arr_off=(runs >= 750))


def main(n: int = 64, seed: int = 5, steps: int = 1500, out: str = ""):
    p1, d_env, _, _ = load_m399_policy("cuda:0")
    rec = run_pass(n, seed, steps, p1=p1, actions=None)
    ACT = rec["ACT"]
    rep = run_pass(n, seed, steps, p1=None, actions=ACT)
    off = offline_from(rec)
    rep_off = offline_from(rep)
    T = steps
    alive = np.arange(T)[:, None] < rec["dead_step"][None, :]
    # online = m["sit_ok"] recorded per step (filtered sit_ok from compute_metrics)
    online1 = rec["SIT"] & alive
    online2 = rep["SIT"] & alive
    off_sit = off["sit_filt"]
    arr_off = off["arr_off"]
    arr_on1 = rec["LONG"].max(0) >= 750
    arr_on2 = rep["LONG"].max(0) >= 750
    # agreements (per-frame over alive frames)
    def agree(a, b):
        return float((a[alive] == b[alive]).mean())
    res = {
        "n_envs": n, "seed": seed, "steps": steps,
        "hist_after_reset": rec["hist_after_reset"],
        "hist_after_manual_reset": rec["hist_after_manual_reset"],
        "replay_hist_after_reset": rep["hist_after_reset"],
        "arrival_offline": int(arr_off.sum()), "arr_off": arr_off.tolist(),
        "arrival_online_pass1": int(arr_on1.sum()), "arr_on1": arr_on1.tolist(),
        "arrival_online_pass2": int(arr_on2.sum()), "arr_on2": arr_on2.tolist(),
        "offline_eq_online_pass1": bool((arr_off == arr_on1).all()),
        "online_pass1_eq_pass2": bool((arr_on1 == arr_on2).all()),
        "offline_eq_online_pass2": bool((arr_off == arr_on2).all()),
        "frame_agree_off_vs_online1": round(agree(off_sit, online1), 6),
        "frame_agree_off_vs_online2": round(agree(off_sit, online2), 6),
        "frame_agree_online1_vs_online2": round(agree(online1, online2), 6),
        "ones_off": int(off_sit.sum()), "ones_online1": int(online1.sum()), "ones_online2": int(online2.sum()),
        "maxrun_off_s": float(off["runs"].max() * 0.02), "maxrun_on1_s": float(rec["LONG"].max() * 0.02),
        "maxrun_on2_s": float(rep["LONG"].max() * 0.02),
        "off_vs_online2_diff_frames": int(np.abs(off_sit.astype(int) - online2.astype(int)).sum()),
        "online1_vs_online2_diff_frames": int(np.abs(online1.astype(int) - online2.astype(int)).sum()),
    }
    # per-env mismatches for the summary
    mism = np.where(off_sit.astype(int)[alive] != online2.astype(int)[alive])[0]
    res["n_mismatch_frames_off_vs_online2"] = int(len(mism))
    outp = out or f"eval_outputs/q13_openloop_replay_n{n}_s{seed}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[openloop] %s" % json.dumps(res))
    try:
        d_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
