#!/bin/bash
# Dataset1 训练脚本 — 非二部图 (23K 节点, 751K 边)
# 改进版 CRAFT: hidden=128, layers=3, heads=4

python src/train.py \
    --dataset dataset1 \
    --hidden_size 128 --n_layers 3 --n_heads 4 \
    --num_neighbors 32 --loss_type BPR \
    --epochs 50 --batch_size 200 --lr 0.0001 \
    --seed 42
