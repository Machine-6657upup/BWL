#!/bin/bash
# 该脚本用于批量运行所有针对BWL防御的评估攻击

# 设置在4号显卡上运行
export CUDA_VISIBLE_DEVICES=2

set -e


nohup python passive_lia_on_bwl.py --dataset cifar10 --alpha 10 &
nohup python passive_lia_on_bwl.py --dataset cifar10 --alpha 20 &
nohup python passive_lia_on_bwl.py --dataset cifar10 --alpha 30 &
nohup python passive_lia_on_bwl.py --dataset cifar10 --alpha 50 &
nohup python passive_lia_on_bwl.py --dataset cifar10 --alpha 70 &
nohup python passive_lia_on_bwl.py --dataset cifar10 --alpha 100 


echo ""
echo "===================================================="
echo "All BWL evaluation scripts have been executed."
echo "Check results in the 'result/' passiveory."
echo "===================================================="