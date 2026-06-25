#!/bin/bash
# Dataset2 训练脚本 — 二部图 (63K 节点, 2.4M 边)
# 轻量版 CRAFT: hidden=96, layers=2, heads=2 (适配 6GB 显存)

python src/train.py \
    --dataset dataset2 \
    --hidden_size 96 --n_layers 2 --n_heads 2 \
    --num_neighbors 24 --loss_type BPR \
    --epochs 50 --batch_size 128 --lr 0.0001 \
    --seed 42
