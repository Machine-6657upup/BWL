#!/bin/bash
# 该脚本用于批量运行所有针对BWL防御的评估攻击

# 设置在4号显卡上运行
export CUDA_VISIBLE_DEVICES=1

set -e

nohup python direct_lia_on_bwl.py --dataset bcw --alpha 10 &
nohup python direct_lia_on_bwl.py --dataset bcw --alpha 20 &
nohup python direct_lia_on_bwl.py --dataset bcw --alpha 30 &
nohup python direct_lia_on_bwl.py --dataset bcw --alpha 50 &
nohup python direct_lia_on_bwl.py --dataset bcw --alpha 70 &
nohup python direct_lia_on_bwl.py --dataset bcw --alpha 100 &
nohup python direct_lia_on_bwl.py --dataset cifar10 --alpha 10 &
nohup python direct_lia_on_bwl.py --dataset cifar10 --alpha 20 &
nohup python direct_lia_on_bwl.py --dataset cifar10 --alpha 30 &
nohup python direct_lia_on_bwl.py --dataset cifar10 --alpha 50 &
nohup python direct_lia_on_bwl.py --dataset cifar10 --alpha 70 &
nohup python direct_lia_on_bwl.py --dataset cifar10 --alpha 100 &


echo ""
echo "===================================================="
echo "All BWL evaluation scripts have been executed."
echo "Check results in the 'result/' directory."
echo "===================================================="