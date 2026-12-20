from pathlib import Path
import onnx, sys

run = sys.argv[1]
paths = list(Path("logs/rsl_rl/q1_tracking").glob("*_" + run))
assert len(paths) == 1, paths
out = paths[0]
assert any(p.stat().st_size > 0 for p in out.glob("model_*.pt")), out
for rel in ("params/env.yaml", "params/agent.yaml", "policy.onnx", out.name + ".onnx"):
    path = out / rel
    assert path.is_file() and path.stat().st_size > 0, path
    if path.suffix == ".onnx":
        onnx.checker.check_model(str(path))

print("本次产物", out.resolve())
for p in sorted(out.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(out)}  {p.stat().st_size} bytes")
