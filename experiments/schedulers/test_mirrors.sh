#!/bin/bash
# 正确解析相对链接后测速
PKG=nvidia-cuda-nvrtc-cu12
declare -A M=(
  [tuna]="https://pypi.tuna.tsinghua.edu.cn/simple/$PKG/"
  [ustc]="https://mirrors.ustc.edu.cn/pypi/simple/$PKG/"
  [tencent]="https://mirrors.cloud.tencent.com/pypi/simple/$PKG/"
  [bfsu]="https://mirrors.bfsu.edu.cn/pypi/web/simple/$PKG/"
)
for name in tuna ustc tencent bfsu; do
  idx="${M[$name]}"
  base=$(echo "$idx" | sed -E 's#(https?://[^/]+).*#\1#')
  html=$(curl -s --max-time 15 "$idx" 2>/dev/null)
  rel=$(echo "$html" | grep -oE 'href="[^"]*nvidia_cuda_nvrtc_cu12-12\.8\.93[^"]*\.whl' | head -1 | sed 's/href="//')
  if [ -z "$rel" ]; then echo "$name: 索引无 12.8.93 链接"; continue; fi
  # 解析相对路径: idx 目录为 .../simple/pkg/ , ../../packages -> base/packages
  path=$(echo "$rel" | sed -E 's#^\.\./\.\./##')
  url="$base/$path"
  speed=$(curl -s -r 0-4194303 -o /dev/null -w '%{speed_download}' --max-time 12 "$url" 2>/dev/null)
  echo "$name: speed=$speed B/s  url=$url"
done
