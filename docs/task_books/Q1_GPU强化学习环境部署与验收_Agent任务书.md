# Q1 坐板凳项目｜GPU 强化学习环境部署与验收

**请在 D 盘单独安装 WSL 2 版 Ubuntu 22.04，让它使用 Windows 的 RTX 5060。用启元官方 Q1 起身样例完成 1 次 GPU 训练迭代，验证模型导出，并交付一条能重复运行的命令。**

本次只部署和验收训练环境。不启动长时间训练，不连接机器人，不发送控制指令。保留原有 VMware、ROS 2 工作区、Windows 仿真环境及之前的验收记录。

## 一、目前具备什么，还缺什么

| 环境 | 已核实的情况 | 本次处理 |
|---|---|---|
| Windows 主机 | RTX 5060 Laptop，8151 MiB 显存，驱动 591.86，内存约 16 GB。2026-12-15 核查时 D 盘可用约 125 GiB | 沿用现有驱动 |
| Windows 仿真 | `D:\Q1Sim` 已有 MuJoCo、Q1 模型和板凳场景 | 保留，用于看动作和检查碰撞 |
| VMware Ubuntu 22.04 | ROS 2 Humble、`aimdk_msgs` 已能解析模拟数据。客机只识别 VMware SVGA II | 保留，后续做 ROS 2 联调 |
| WSL 2 | 已实测 `wsl.exe --version` 为 2.7.12.0，默认版本 2，可列出 Ubuntu-22.04，目前无已安装发行版 | 新建 `Q1-Train`，验证 GPU |
| 训练软件 | 新环境尚未建立 | 安装 Python 3.11、CUDA 版 PyTorch、Warp、MuJoCo Warp、启元版 mjlab 和 Q1 训练项目 |

旧验收记录里的 WSL 命令拦截问题本次没有复现。部署时复查即可，无需修改安全策略。新环境无需重复安装 ROS 2、Docker 或 Isaac Lab。

## 二、在 D 盘创建训练环境

用 Windows PowerShell 复查。若已有同名发行版或目标目录有数据，先核对归属，保留已有内容，不重复安装或注销发行版。

```powershell
nvidia-smi
Get-PSDrive D
wsl.exe --status
wsl.exe --list --verbose
wsl.exe --list --online
Test-Path -LiteralPath 'D:\WSL\Q1-Train'
```

确认是首次部署后执行。安装程序首次启动时，由用户在本机完成需要的 Linux 账号初始化，不在聊天或日志中记录密码。

```powershell
New-Item -ItemType Directory -Path 'D:\WSL' -Force | Out-Null
wsl.exe --install Ubuntu-22.04 --name Q1-Train --location 'D:\WSL\Q1-Train' --version 2 --no-launch
if ($LASTEXITCODE -ne 0) { throw 'WSL 安装失败，请核对安装日志和发行版列表' }
wsl.exe --list --verbose
wsl.exe -d Q1-Train
```

核实发行版为 WSL 2，虚拟磁盘实际位于 D 盘。把代码、环境、缓存和训练日志放在发行版的 Linux 主目录中。下面均在该发行版的 Bash 中操作。

```bash
cat /etc/os-release
df -h "$HOME"
free -h
ls -l /dev/dxg
nvidia-smi || /usr/lib/wsl/lib/nvidia-smi
```

**先确认 Linux 中能看到 RTX 5060。** 若失败，先核查 WSL 版本、GPU 映射和主机驱动，保留错误信息。WSL 使用 Windows 驱动，不在 Linux 内安装 NVIDIA 显卡驱动或 `cuda-drivers`，也无需预装整套 CUDA Toolkit。遇到需要重启或修改主机配置的情况，先说明影响。

## 三、安装官方训练项目

在该发行版内准备 Git、CA 证书、编译工具、EGL 和 OpenGL 运行库。使用独立的 Conda 环境。若未安装 Conda，可按[启元安装指南](https://github.com/QyroTech/qyro_rl_mjlab/blob/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/doc/setup_zh.md)安装 Miniconda 或使用 Miniforge。后续命令假定当前 shell 已能调用 `conda`。

以下为首次部署步骤。分段执行，失败就先处理当前错误。重跑时复用已经建好的环境和仓库，勿覆盖本地修改。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates build-essential libegl1 libgl1 libglfw3 libglib2.0-0
conda create -y -n q1-train python=3.11 pip
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate q1-train
mkdir -p ~/q1-training
cd ~/q1-training
git clone https://github.com/QyroTech/qyro_rl_mjlab.git
cd qyro_rl_mjlab
git checkout --detach c03c9c76358d2a75c425200f4cef80fd4f02e8a6
git clone https://github.com/QyroTech/mjlab.git
git -C mjlab checkout --detach 4a19cb64fcc2c25f372d75adf998f8a79f55b727
git rev-parse HEAD
git -C mjlab rev-parse HEAD
```

采用启元维护的 mjlab 分支。下面是根据[项目依赖](https://github.com/QyroTech/mjlab/blob/4a19cb64fcc2c25f372d75adf998f8a79f55b727/pyproject.toml)和可用 Linux 安装包选的起始组合，尚待本机实跑。先装 CUDA 12.8 版 PyTorch，再装两个项目。主机驱动显示的 CUDA 版本无需与 Python 包版本完全相同。

```bash
cd ~/q1-training/qyro_rl_mjlab
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "warp-lang==1.12.0" "mujoco==3.7.0" "mujoco-warp==3.7.0.1" "rsl-rl-lib==5.0.1" "tyro==1.0.1" "tensordict==0.10.0" -e ./mjlab
python -m pip install -e .
python -m pip check
```

若遇版本冲突，参考该提交的 `mjlab/uv.lock` 和官方安装说明，在独立环境内解决并记录实装版本。不要把 Windows 虚拟环境复制进 Ubuntu。

## 四、验收 GPU、数据和训练

### A. 检查实际运算和起身样例

```bash
cd ~/q1-training/qyro_rl_mjlab
export CUDA_VISIBLE_DEVICES=0
python - <<'PY'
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
PY
```

### B. 完成一次训练迭代

在仓库根目录运行。先检查 `--help`，确认并行数和迭代上限生效。默认配置可能训练 30001 轮，不要直接运行默认命令。启用本地 TensorBoard 日志，不上传训练数据。首次运行 Warp 可能需要编译内核。

```bash
set -e -o pipefail
cd ~/q1-training/qyro_rl_mjlab
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
task=Q1-Tracking-No-State-Estimation
python scripts/train.py "$task" --help
run="gpu_check_$(date +%Y%m%d_%H%M%S)"
mkdir -p ~/q1-training/checks
log="$HOME/q1-training/checks/$run.log"
python -u scripts/train.py "$task" \
  --motion-file=src/assets/motions/q1/q1_getUp.npz \
  --env.scene.num-envs=4 \
  --agent.max-iterations=1 \
  --agent.save-interval=1 \
  --agent.logger=tensorboard \
  --agent.run-name="$run" 2>&1 | tee "$log"
grep -F 'device=cuda:0' "$log"
python - "$run" <<'PY'
from pathlib import Path
import onnx, sys
paths = list(Path("logs/rsl_rl/q1_tracking").glob("*_" + sys.argv[1]))
assert len(paths) == 1, paths
out = paths[0]
assert any(p.stat().st_size > 0 for p in out.glob("model_*.pt")), out
for rel in ("params/env.yaml", "params/agent.yaml", "policy.onnx", out.name + ".onnx"):
    path = out / rel
    assert path.is_file() and path.stat().st_size > 0, path
    if path.suffix == ".onnx":
        onnx.checker.check_model(str(path))
print("本次产物", out.resolve())
PY
```

另开终端用 `nvidia-smi` 采样，记录训练期间显存最高观测值及采样间隔。显存不足可把并行数从 4 降至 2 或 1，保留单轮上限。若 WSL 无法提供某项统计，写清缺项。训练和导出分开报告，定位首次错误后再复测。仓库内自带的旧 ONNX 不能作为本次产物。

## 五、交付标准

请在 `D:\Q1Sim\gpu-training\` 新建交付目录，保留原 `验收记录.md`。交付以下内容。

- **GPU训练环境验收.md**　写明发行版名、实际磁盘路径、Python 和依赖版本、两仓库提交号、GPU 型号、并行数、训练耗时、显存观测值和输出目录。逐项写明通过、失败或未验证。
- **复现脚本与日志**　提供从 Windows 启动单轮训练的入口，自动进入指定 WSL 发行版和 Conda 环境。保存本次训练日志、`pip freeze` 和产物清单。新开终端复跑，验证退出码为 0、日志显示 `device=cuda:0`、完成迭代并产生新的检查点和两份通过检查的 ONNX。

**完成标准是官方起身样例能在本机 GPU 上训练并导出。** 要让小熊坐板凳再站起，下一阶段还要把板凳和改装参数加入训练场景，设计坐起参考轨迹或新任务与奖励，验证坐稳和起立。单轮样例产物不用于真机。

参考资料 · [微软 WSL 命令](https://learn.microsoft.com/zh-cn/windows/wsl/basic-commands) · [NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) · [启元训练入口](https://github.com/QyroTech/qyro_rl_mjlab/blob/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/scripts/train.py) · [启元模型导出](https://github.com/QyroTech/qyro_rl_mjlab/blob/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/src/tasks/tracking/rl/runner.py)
