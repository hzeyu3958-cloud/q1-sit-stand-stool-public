import re
from pathlib import Path

root = Path("/root/q1-training/q1-sit-stand-stool")
d = root / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_02-25-48_overnight_t30_C2_base_cont20"
print("files:", [p.name for p in d.iterdir()][:20])
for name in ("agent.yaml", "env.yaml"):
    p = d / "params" / name
    if not p.exists():
        print("missing", p)
        continue
    txt = p.read_text(errors="replace")
    for key in (
        "num_envs", "num_steps_per_env", "max_iterations", "learning_rate",
        "gamma", "lam", "entropy_coef", "desired_kl", "clip_param",
        "num_learning_epochs", "num_mini_batches", "episode_length_s",
    ):
        for m in re.finditer(rf"^\s*{key}\s*:\s*(.+)$", txt, re.M):
            print(f"{name}: {key} = {m.group(1).strip()}")

print("\n=== stage1b trial6 train log: iteration metrics ===")
log = (root / "logs/stage1b/train_06_G6_g998_lr3e5_BC.log").read_text(errors="replace")
blocks = log.split("Learning iteration ")
print("iterations logged:", len(blocks) - 1)
PATS = {
    "reward": r"Mean reward://s*([//d.//-eE]+)",
    "eplen": r"Mean episode length://s*([//d.]+)",
    "std": r"Mean action std://s*([//d.]+)",
    "kl": r"Mean KL://s*([//d.//-eE]+)",
    "seat": r"Episode_Reward/seat_support://s*([//d.//-eE]+)",
}
for b in blocks[1:6] + blocks[-3:]:
    it = b.split()[0] if b.split() else "?"
    vals = []
    for k, pat in PATS.items():
        m = re.search(pat, b)
        vals.append(k + "=" + (m.group(1) if m else "-"))
    print("it=%s %s" % (it, " ".join(vals)))
