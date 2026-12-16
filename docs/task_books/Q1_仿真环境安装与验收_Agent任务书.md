# Q1 坐板凳项目 · 仿真环境安装与验收

请在这台电脑的 D 盘搭建可重复启动的离线环境。先让我看到 Q1 和板凳，再验证官方训练框架能使用显卡。本次只做环境搭建和小规模测试，不接真机、不下发控制指令、不启动长时间训练。

## 1. 先复用已安装的部分

| 本机项目 | 已核查的情况 |
|---|---|
| Windows 主机 | RTX 5060 Laptop，约 8 GB 显存，驱动 591.86。D 盘检查时约剩 134 GB |
| D:\Q1Sim\.venv | Python 3.12.10，MuJoCo 4.1.0，Pillow 已安装，pip check 通过 |
| D:\Q1Sim\qyro-q1-urdf | [官方模型](https://github.com/QyroTech/qyro-q1-urdf)，提交 8885355。三个 XML 都能加载，只有 q1_v3_mc.xml 含 22 个执行器 |
| D:\ubuntu\Ubuntu22.04.vmx | VMware 虚拟机，配置里有虚拟显卡。尚未验证客机 CUDA。上次检查未发现已安装的 WSL 发行版 |

目前只验证过模型加载。图形窗口、物理推进、GPU 训练和坐起动作均未验证。请保留已有虚拟机、Python 环境和官方模型原文件。

## 2. 第一优先级 · Windows 本地仿真

这一步不依赖 CUDA、Docker、ROS 2 或 Ubuntu。先用 PowerShell 复核环境。

```powershell
Set-Location -LiteralPath 'D:\Q1Sim'
$python = '.\.venv\Scripts\python.exe'
& $python -m pip check
& $python -c "import mujoco as m, numpy as np; a=m.MjModel.from_xml_path('qyro-q1-urdf/xml/q1_v3_mc.xml'); d=m.MjData(a); m.mj_step(a,d,nstep=100); print(m.__version__,a.nu,d.time); assert a.nu==22 and d.time>0 and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()"
```

- 在 D:\Q1Sim 下创建独立场景，复用官方模型和地面，增加有碰撞体的固定板凳。凳高、宽度、深度和位置可调，示例尺寸注明待实测。初始位置避免穿模。
- 提供双击启动的 Start-Q1.bat，使用上述虚拟环境，默认暂停，镜头同时看清机器人和板凳。写明播放、暂停、复位操作。验证从其他工作目录也能启动。
- 实际打开窗口、推进仿真并复位，保存截图和测试日志。无平衡控制时模型可能倒下，单独记录。静态姿态或固定骨盆不能证明动态平衡。
- 先交付这一部分。即使后续 GPU 配置受阻，也要保证 Windows 入口能用。

## 3. 第二优先级 · 官方 GPU 训练环境

1. 在已有 Ubuntu 客机内检查系统版本、磁盘和 nvidia-smi。VMware 的 3D 加速不代表可运行 CUDA。若只有虚拟显卡，不要在客机反复安装 NVIDIA 驱动。
2. 若客机不能运行 CUDA，优先评估独立的 WSL2 Ubuntu 22.04，将发行版虚拟磁盘、环境和训练数据放在 D 盘。先检查 wsl --status、wsl --version 和 wsl --help 对安装位置的支持。涉及启用系统功能、重启或改变现有虚拟化配置时先告知用户影响并等确认。保留 VMware，勿注销已有发行版。WSL2 使用 Windows 主机的 NVIDIA 驱动。
3. 按[官方安装指南](https://github.com/QyroTech/qyro_rl_mjlab/blob/HEAD/doc/setup_en.md)配置 Git、Miniconda 和独立的 Python 3.11 环境。已有兼容工具可复用。安装 [QyroTech 维护的 mjlab](https://github.com/QyroTech/mjlab) 和 [qyro_rl_mjlab](https://github.com/QyroTech/qyro_rl_mjlab)，按仓库版本约束安装支持 RTX 5060 的 PyTorch、CUDA 运行库及 Warp。记录两个仓库的提交号。勿覆盖 Windows 的 MuJoCo 环境。
4. 在训练环境执行以下检查，确认真实 GPU 运算成功。

```bash
nvidia-smi
python -m pip check
python - <<'PY'
import torch, warp as wp, mjlab
assert torch.cuda.is_available()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.ones((32, 32), device="cuda")
assert (x @ x)[0, 0].item() == 32
wp.init()
assert wp.is_cuda_available()
PY
```

5. 按官方 README 运行 Q1-Tracking-No-State-Estimation 的 q1_getUp.npz 示例。先核查当前版本的命令行参数，将并行环境数降到 1 至 4，关闭可视化，完成至少一次训练迭代并记录显存峰值。示例是起身，只用于检验工具链。若依赖冲突或显存不足，保留原始报错和尝试记录。

## 4. 后续按需安装

需要测试 ROS 2 运控通信时，再按 [sim_mujoco_x86](https://github.com/QyroTech/sim_mujoco_x86/blob/HEAD/README_x86.md) 配置 Linux Docker、图形显示及 [mc_framework_q1](https://github.com/QyroTech/mc_framework_q1)。保持仿真网络与实体机器人隔离。当前不需要安装 Isaac Sim、Isaac Lab 或真机端软件。

## 5. 交付

将启动入口、场景、截图和验收记录放在 D:\Q1Sim。报告中分别给出窗口显示、物理推进、CUDA 运算、官方示例训练的实测结果、复现命令及失败原因。注明实际使用的系统、目录、软件版本和磁盘占用。后续开发坐起动作前，需补充板凳实测尺寸、熊头和熊掌的质量及重心数据。
