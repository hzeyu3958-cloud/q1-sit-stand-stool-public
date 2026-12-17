import sys, numpy as np, torch, warp as wp, mujoco, mujoco_warp, mjlab
print(sys.executable, torch.__version__, torch.version.cuda, mujoco.__version__)
assert torch.cuda.is_available(), "PyTorch 未识别 CUDA"
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.ones((32, 32), device="cuda:0")
assert (x @ x)[0, 0].item() == 32
wp.init()
assert wp.is_cuda_available(), "Warp 未识别 CUDA"
buf = wp.zeros(32, dtype=wp.float32, device="cuda:0")
wp.synchronize_device("cuda:0")
print("Warp", buf.device)
with np.load("src/assets/motions/q1/q1_getUp.npz", allow_pickle=False) as d:
    assert d["joint_pos"].shape == d["joint_vel"].shape == (350, 22)
    assert float(d["fps"][0]) == 50
    for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
              "body_lin_vel_w", "body_ang_vel_w"):
        assert np.isfinite(d[k]).all(), k
print("GPU 和官方样例检查通过")
