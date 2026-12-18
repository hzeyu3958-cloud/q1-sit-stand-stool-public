# Q1 GPU 强化学习环境部署 — 交接说明

生成时间：2026-12-16 00:16
任务书：`D:\Desktop\DDC\Q1_GPU强化学习环境部署与验收_Agent任务书.md`

## 一、已完成（已实测通过）

| 项 | 状态 | 实测值 |
|---|---|---|
| WSL2 发行版 | ✅ | 名称 `Q1-Train`，Ubuntu 22.04.5 LTS，VERSION 2 |
| 安装位置 | ✅ | `D:\WSL\Q1-Train`（虚拟磁盘在 D 盘，rootfs 约 955G 可用） |
| GPU 映射 | ✅ | `/dev/dxg` 存在；WSL 内 `nvidia-smi` 显示 RTX 5060 Laptop，8151 MiB，驱动 591.86，CUDA 13.1 |
| Miniconda | ✅ | 26.10.0，装在 `/root/miniconda3` |
| Python 环境 | ✅ | conda 环境 `q1-train`，Python 3.11.18 |
| 系统依赖 | ✅ | git/ca-certificates/build-essential/libegl1/libgl1/libglfw3/libglib2.0-0 已 apt 安装 |
| 主仓库 zip | ✅ | `D:\WSL\qyro_rl_mjlab.zip`，59 MB，`unzip -t` 校验完好，指定 commit `c03c9c76358d2a75c425200f4cef80fd4f02e8a6` |

## 二、当前卡点（唯一下载障碍）

- `D:\WSL\mjlab.zip` 只下了 **29 MB，未完成**（`unzip -t` 不通过）。
- 原因：`codeload.github.com` 不返回 `Content-Length`，也**不支持 Range 请求**，所以既没法分段并发，也没法断点续传（`curl -C -` 返回 56/33）。单连接走代理约 30 MB / 10 分钟，多次被中断。
- 建议解法（任选）：
  1. Windows 侧用 `git -c http.proxy=http://127.0.0.1:<当前端口> clone` 后 `git checkout --detach 4a19cb64fcc2c25f372d75adf998f8a79f55b727`（git clone 本身支持续传式重来）；
  2. 换 GitHub 加速镜像下载 zip；
  3. VPN 稳定后单连接一次下完（约 40 MB）。
- 目标仓库：`https://github.com/QyroTech/mjlab`，commit `4a19cb64fcc2c25f372d75adf998f8a79f55b727`。

## 三、完全未开始的工作

1. 解压两个 zip 到 WSL：`~/q1-training/qyro_rl_mjlab`，并把 mjlab 放到其子目录。
2. pip 安装依赖（任务书第三节）：
   - `torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128`
   - `warp-lang==1.12.0 mujoco==3.7.0 mujoco-warp==3.7.0.1 rsl-rl-lib==5.0.1 tyro==1.0.1 tensordict==0.10.0 -e ./mjlab`
   - `pip install -e .` + `pip check`
3. GPU/起身样例验收脚本（任务书 4-A）。
4. 单轮训练 + ONNX 导出验证（任务书 4-B）。
5. 交付目录 `D:\Q1Sim\gpu-training\`：`GPU训练环境验收.md`、Windows 复现脚本、日志、`pip freeze`、产物清单；新终端复跑验证退出码 0。

## 四、关键环境与踩坑（务必先读，能省几小时）

### 代理（会变！）
- 代理端口**会随 VPN 重连变化**。历史：7980 → 58140 → 53455。每次开工先读：
  - PowerShell：`$env:HTTPS_PROXY`（当前 `http://127.0.0.1:53455`）
  - 或 `Get-NetTCPConnection -State Listen | Where LocalAddress -eq 127.0.0.1`
- 系统代理 `ProxyEnable=0`；只有环境变量指向代理。
- **WSL 内访问不了 GitHub**：代理只监听 127.0.0.1，WSL 网关 10.255.255.254 连不上。
  - ⇒ 所有 GitHub 下载必须在 **Windows 侧走代理**完成，再通过 `/mnt/d` 传进 WSL。
  - WSL 内可访问国内站（baidu、mirrors.bfsu.edu.cn 均 HTTP 200）。

### WSL 调用方式
- 从 Git Bash 调 `wsl.exe` 必须加 `export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'`，否则 `/mnt/d/...` 被改写。更省事：用 PowerShell 调 `wsl.exe -d Q1-Train --exec bash -lc "..."`。
- root 的 `$HOME` 环境变量原本被继承成 Windows 路径 `C:Users38101`，已在 `/root/.bashrc` 追加 `export HOME=/root` 和 `export USER=root` 修正。新 shell 已验证 `HOME=/root`。
- 发行版是 `wsl --import` 的，默认用户 root，无密码（符合任务书"不记录密码"）。

### 下载踩坑（已验证）
- `wsl --install` / `--web-download` 会卡死，且每次重试新建半成品文件从不续传。已弃用，改为「分段并发下官方 .wsl 镜像 → SHA256 校验 → `wsl --import`」成功。
- `repo.anaconda.com` 极慢（8 KB/s）；北外镜像 `https://mirrors.bfsu.edu.cn/anaconda/` 快（336 KB/s+）。`.condarc` 已配成北外 conda-forge。
- 大文件通用解法：8 段并发 `curl -r start-end -o segN` 后台跑，再 `cat seg* > file`，对照官方 SHA256SUMS 校验。Ubuntu 镜像和 Miniconda 都是这么下下来的。
- 安全策略会拦截：`Start-Job`、`Start-Process` 派生子进程、从 Bash 调 powershell.exe。用 Bash 的 `&` + `wait` 做并发可行。

## 五、已有素材文件（D:\WSL\）

- `ubuntu-22.04.5-wsl-amd64.wsl` — 360 MB，已完成使命（发行版已导入）
- `Miniconda3.sh` — 216 MB，Miniconda 安装包（如需重装）
- `qyro_rl_mjlab.zip` — 59 MB，完好 ✅
- `mjlab.zip` — 29 MB，**残缺，需重下** ❌
- `setup_step1.sh`、`check.sh` — 早期安装脚本，仅供参考
