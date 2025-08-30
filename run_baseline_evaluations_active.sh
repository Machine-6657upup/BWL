#!/bin/bash
# 该脚本用于批量运行所有针对BWL防御的评估攻击

# 设置在4号显卡上运行
export CUDA_VISIBLE_DEVICES=0

set -e

nohup python active_lia.py --dataset bcw  &
nohup python direct_lia.py --dataset bcw  &
nohup python passive_lia.py --dataset bcw  &
nohup python active_lia.py --dataset cifar10 &
nohup python direct_lia.py --dataset cifar10  &
nohup python passive_lia.py --dataset cifar10 



echo ""
echo "===================================================="
echo "All baseline evaluation scripts have been executed."
echo "Check results in the 'result/' activeory."
echo "===================================================="