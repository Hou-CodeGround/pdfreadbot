#!/usr/bin/env bash
# 下载测试使用的三篇 arXiv 论文：
#   1810.04805  BERT        —— 双栏 + 大量结构图
#   1706.03762  Transformer —— 单栏 + 大量公式
#   1512.03385  ResNet      —— 双栏 + 大量表格/图表
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/papers

for id in 1810.04805 1706.03762 1512.03385; do
  out="data/papers/${id}.pdf"
  if [[ -s "$out" ]]; then
    echo "skip  $out"
  else
    echo "fetch $out"
    curl -sSL -o "$out" "https://arxiv.org/pdf/${id}"
  fi
done
