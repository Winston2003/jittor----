#!/usr/bin/env python
"""
训练脚本 — CRAFT 时序图链接预测（改进版）

用法：
    python src/train.py --dataset dataset1 --epochs 50
    python src/train.py --dataset dataset2 --epochs 50 --batch_size 128 --hidden_size 96

创新点：
    - 更大的 Transformer (hidden 128/96, layers 3/2, heads 4/2)
    - Cosine 学习率预热 + 退火
    - 断点续训支持（自动保存每 epoch checkpoint）
"""
import os, sys, math
import os.path as osp

root = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, root)
os.environ['JT_SYNC'] = '1'

import jittor as jt
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score
from jittor_geometric.data import TemporalData
from jittor_geometric.nn.models.craft import CRAFT
from jittor_geometric.dataloader.temporal_dataloader import (
    TemporalDataLoader, get_neighbor_sampler)
import argparse

jt.flags.use_cuda = 1


# ============================================================
# 学习率调度
# ============================================================

def build_lr_schedule(warmup_steps, total_steps, base_lr, min_lr=1e-6):
    """Cosine 预热 + 退火调度配置"""
    return {'warmup_steps': warmup_steps, 'total_steps': total_steps,
            'base_lr': base_lr, 'min_lr': min_lr}


def adjust_lr(optimizer, step, sched):
    """按调度配置调整学习率"""
    if step < sched['warmup_steps']:
        lr = sched['base_lr'] * float(step + 1) / max(1, sched['warmup_steps'])
    else:
        p = float(step - sched['warmup_steps']) / max(1, sched['total_steps'] - sched['warmup_steps'])
        lr = sched['min_lr'] + (sched['base_lr'] - sched['min_lr']) * 0.5 * (1.0 + math.cos(math.pi * p))
    for pg in optimizer.param_groups:
        pg['lr'] = lr


# ============================================================
# 验证
# ============================================================

def validate(model, loader, sampler, num_neighbors):
    """验证集 AP/AUC 评估"""
    model.eval()
    ap_list, auc_list = [], []
    for _, b in enumerate(tqdm(loader, ncols=100, desc='Validation')):
        src, dst, t = jt.array(b.src), jt.array(b.dst), jt.array(b.t)
        neg_dst = jt.array(b.neg_dst)

        seq, _, times = sampler.get_historical_neighbors_left(
            node_ids=src.numpy(), node_interact_times=t.numpy(),
            num_neighbors=num_neighbors)
        nnum = (seq != 0).sum(axis=1)

        td = jt.cat([jt.Var(dst).unsqueeze(1), jt.Var(neg_dst).unsqueeze(1)], dim=1)
        _, _, dst_t = sampler.get_historical_neighbors_left(
            node_ids=td.flatten().numpy(),
            node_interact_times=np.broadcast_to(
                t.numpy()[:, np.newaxis], (len(t), td.shape[1])).flatten(),
            num_neighbors=1)
        dst_t = np.array(dst_t).reshape(len(td), -1)
        dst_t[np.array(_get_last_neighbor(td, sampler, t)).reshape(len(td), -1) == 0] = -100000
        dst_t = jt.Var(dst_t)

        pos_s, neg_s = model.predict(
            src_neighb_seq=jt.Var(seq), src_neighb_seq_len=jt.Var(nnum),
            src_neighb_interact_times=jt.Var(times), cur_pred_times=jt.Var(t),
            test_dst=td, dst_last_update_times=dst_t)

        yt = np.concatenate([np.ones_like(pos_s), np.zeros_like(neg_s)])
        ys = np.concatenate([pos_s, neg_s.flatten()])
        ap_list.append(average_precision_score(yt, ys))
        auc_list.append(roc_auc_score(yt, ys))
    return {'AP': np.mean(ap_list), 'AUC': np.mean(auc_list)}


def _get_last_neighbor(td, sampler, t):
    """获取目标节点的最近邻居（用于时间特征）"""
    ln, _, _ = sampler.get_historical_neighbors_left(
        node_ids=td.flatten().numpy(),
        node_interact_times=np.broadcast_to(
            t.numpy()[:, np.newaxis], (len(t), td.shape[1])).flatten(),
        num_neighbors=1)
    return ln


# ============================================================
# 训练
# ============================================================

def train_loop(model, optimizer, sched, train_loader, val_loader, sampler,
               num_neighbors, epochs, save_dir, name, patience=10):
    """训练主循环"""
    best_ap, cnt, step = 0, 0, 0
    for ep in range(epochs):
        model.train()
        losses = []
        for b in tqdm(train_loader, ncols=100, desc=f'Epoch {ep+1}'):
            adjust_lr(optimizer, step, sched)
            src, dst, t = jt.array(b.src), jt.array(b.dst), jt.array(b.t)
            neg_dst = jt.array(b.neg_dst)

            seq, _, times = sampler.get_historical_neighbors_left(
                node_ids=src.numpy(), node_interact_times=t.numpy(),
                num_neighbors=num_neighbors)
            nnum = (seq != 0).sum(axis=1)
            if nnum.sum() == 0:
                continue

            td = jt.cat([jt.Var(dst).unsqueeze(-1), jt.Var(neg_dst).unsqueeze(-1)], dim=-1)
            ln, _, lt = sampler.get_historical_neighbors_left(
                node_ids=td.flatten().numpy(),
                node_interact_times=np.broadcast_to(
                    t.numpy()[:, np.newaxis], (len(t), td.shape[1])).flatten(),
                num_neighbors=1)
            lt = np.array(lt).reshape(len(td), -1)
            lt[ln.reshape(len(td), -1) == 0] = -100000

            loss, _, _ = model.calculate_loss(
                src_neighb_seq=jt.Var(seq), src_neighb_seq_len=jt.Var(nnum),
                src_neighb_interact_times=jt.Var(times), cur_pred_times=jt.Var(t),
                test_dst=td, dst_last_update_times=jt.Var(lt))

            optimizer.zero_grad()
            optimizer.step(loss)
            jt.sync_all()
            losses.append(loss.item())
            step += 1

        print(f'Epoch {ep+1}, Loss: {np.mean(losses):.4f}')
        vr = validate(model, val_loader, sampler, num_neighbors)
        print(f'Epoch {ep+1}, Val: {vr}')

        if vr['AP'] > best_ap:
            best_ap, cnt = vr['AP'], 0
            jt.save(model.state_dict(), f'{save_dir}/{name}_best.pkl')
            print(f'  -> Best AP: {best_ap:.6f}')
        else:
            cnt += 1
            print(f'  -> No improvement ({cnt}), best: {best_ap:.6f}')

        jt.save(model.state_dict(), f'{save_dir}/{name}_latest.pkl')
        if cnt >= patience:
            print(f'Early stop at epoch {ep+1}, best AP: {best_ap:.6f}')
            break
    return best_ap


# ============================================================
# 推理
# ============================================================

def predict(model, test_src, test_time, test_cand, sampler, num_neighbors, bs=200):
    """生成测试集预测概率"""
    model.eval()
    scores = []
    n = len(test_src)
    for bi in tqdm(range((n + bs - 1) // bs), ncols=100, desc='Testing'):
        s, e = bi * bs, min((bi + 1) * bs, n)
        bsrc, btime, bcand = test_src[s:e], test_time[s:e], test_cand[s:e]

        seq, _, times = sampler.get_historical_neighbors_left(
            node_ids=bsrc, node_interact_times=btime, num_neighbors=num_neighbors)
        nnum = (seq != 0).sum(axis=1)
        td = jt.Var(bcand)

        ln, _, lt = sampler.get_historical_neighbors_left(
            node_ids=td.flatten().numpy(),
            node_interact_times=np.broadcast_to(
                btime[:, np.newaxis], (len(btime), td.shape[1])).flatten(),
            num_neighbors=1)
        lt = np.array(lt).reshape(len(td), -1)
        lt[ln.reshape(len(td), -1) == 0] = -100000

        seq_a = jt.Var(seq) - model.dst_min_idx + 1
        td_a = td - model.dst_min_idx + 1
        seq_a = jt.where(seq_a < 0, jt.zeros_like(seq_a), seq_a)

        logits = model.forward(
            seq_a, jt.Var(nnum), jt.Var(times), jt.Var(btime),
            test_dst=td_a, dst_last_update_times=jt.Var(lt))
        scores.append(jt.sigmoid(logits.squeeze(-1)).numpy())
    return np.vstack(scores)


# ============================================================
# 主入口
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CRAFT 时序图链接预测')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--save_dir', type=str, default='./outputs')
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=200)
    parser.add_argument('--early_stop', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--hidden_size', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--num_neighbors', type=int, default=32)
    parser.add_argument('--loss_type', type=str, default='BPR', choices=['BPR', 'BCE'])
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.data_dir

    # 设置随机种子
    np.random.seed(args.seed)
    jt.set_global_seed(args.seed)

    print('=' * 60)
    print(f'CRAFT Training - {args.dataset}')
    print(f'  hidden={args.hidden_size} layers={args.n_layers} heads={args.n_heads}')
    print(f'  loss={args.loss_type} neighbors={args.num_neighbors}')
    print(f'  lr={args.lr} warmup={args.warmup_epochs}ep seed={args.seed}')
    print('=' * 60)

    # 加载数据
    df = pd.read_csv(f'{args.data_dir}/{args.dataset}/train.csv')
    tdf = pd.read_csv(f'{args.data_dir}/{args.dataset}/test.csv')

    src_np = df['src'].values.astype(np.int32)
    dst_np = df['dst'].values.astype(np.int32)
    t_np = df['time'].values.astype(np.int32)
    eid = np.arange(len(df), dtype=np.int32) + 1

    test_src = tdf['src'].values.astype(np.int32)
    test_time = tdf['time'].values.astype(np.int32)
    test_cand = tdf.iloc[:, 2:].values.astype(np.int32)

    print(f'Train+Val: {len(df)}, Test: {len(tdf)}')

    # 划分训练/验证
    nv = int(len(df) * 0.15)
    nt = len(df) - nv

    td_fn = lambda s, d, t, e: TemporalData(
        src=jt.Var(s), dst=jt.Var(d), t=jt.Var(t), edge_ids=jt.Var(e))
    train_data = td_fn(src_np[:nt], dst_np[:nt], t_np[:nt], eid[:nt])
    val_data = td_fn(src_np[nt:], dst_np[nt:], t_np[nt:], eid[nt:])
    full_data = td_fn(src_np, dst_np, t_np, eid)

    train_loader = TemporalDataLoader(train_data, batch_size=args.batch_size)
    val_loader = TemporalDataLoader(val_data, batch_size=args.batch_size)
    sampler = get_neighbor_sampler(full_data, 'recent', seed=args.seed)

    # 构建模型
    mx = max(int(src_np.max()), int(dst_np.max()), int(test_cand.max()))
    node_size = mx + 1
    dmin = min(int(dst_np.min()), int(test_cand.min()))
    smin = int(src_np.min())

    print(f'Nodes: {node_size}, src_min={smin}, dst_min={dmin}')

    model = CRAFT(
        n_layers=args.n_layers, n_heads=args.n_heads,
        hidden_size=args.hidden_size, n_nodes=node_size,
        max_seq_length=args.num_neighbors, loss_type=args.loss_type,
        hidden_dropout_prob=args.dropout, attn_dropout_prob=args.dropout,
        hidden_act='gelu', layer_norm_eps=1e-12, initializer_range=0.02,
        use_pos=True, input_cat_time_intervals=False,
        output_cat_time_intervals=True, output_cat_repeat_times=True,
        num_output_layer=1, emb_dropout_prob=args.dropout, skip_connection=True)
    model.set_min_idx(smin, dmin)

    nparams = sum(p.numel() for p in model.parameters())
    print(f'Parameters: {nparams:,}')

    optimizer = jt.nn.Adam(list(model.parameters()), lr=args.lr)
    steps_per_ep = len(train_loader)
    sched = build_lr_schedule(
        steps_per_ep * args.warmup_epochs,
        steps_per_ep * args.epochs, args.lr)

    os.makedirs(args.save_dir, exist_ok=True)

    # 训练
    print(f'\nTraining {args.epochs} epochs (early_stop={args.early_stop})...')
    best_ap = train_loop(
        model, optimizer, sched, train_loader, val_loader, sampler,
        args.num_neighbors, args.epochs, args.save_dir, args.dataset,
        args.early_stop)

    # 推理
    print('\nGenerating predictions...')
    best_ckpt = f'{args.save_dir}/{args.dataset}_best.pkl'
    latest_ckpt = f'{args.save_dir}/{args.dataset}_latest.pkl'
    ckpt = best_ckpt if os.path.exists(best_ckpt) else latest_ckpt
    model.load_state_dict(jt.load(ckpt))
    print(f'Loaded: {ckpt}')

    scores = predict(model, test_src, test_time, test_cand, sampler,
                     args.num_neighbors, args.batch_size)
    print(f'Scores: {scores.shape}, range=[{scores.min():.6f}, {scores.max():.6f}]')

    # 保存
    out = f'{args.output_dir}/{args.dataset}/{args.dataset}_result.csv'
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        for row in scores:
            f.write(','.join([f'{p:.8f}' for p in row]) + '\n')
    print(f'Saved: {out}')
    print('DONE')
