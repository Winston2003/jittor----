"""工具函数：学习率调度、验证、推理等"""

import math
import numpy as np
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score
import jittor as jt


def build_lr_schedule(warmup_steps, total_steps, base_lr, min_lr=1e-6):
    """构建 Cosine 预热+退火学习率调度配置。

    Args:
        warmup_steps: 预热步数
        total_steps: 总训练步数
        base_lr: 基础学习率
        min_lr: 最小学习率

    Returns:
        dict: 调度配置
    """
    return {
        'warmup_steps': warmup_steps,
        'total_steps': total_steps,
        'base_lr': base_lr,
        'min_lr': min_lr,
    }


def adjust_lr(optimizer, step, schedule):
    """根据调度配置调整学习率。

    Args:
        optimizer: Jittor 优化器
        step: 当前步数
        schedule: build_lr_schedule 返回的配置
    """
    warmup = schedule['warmup_steps']
    total = schedule['total_steps']
    base = schedule['base_lr']
    min_lr = schedule['min_lr']

    if step < warmup:
        lr = base * float(step + 1) / float(max(1, warmup))
    else:
        progress = float(step - warmup) / float(max(1, total - warmup))
        lr = min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))

    for pg in optimizer.param_groups:
        pg['lr'] = lr


def validate(model, loader, neighbor_sampler, num_neighbors):
    """验证集评估，返回 AP 和 AUC。

    Args:
        model: CRAFT 模型
        loader: TemporalDataLoader
        neighbor_sampler: 邻居采样器
        num_neighbors: 采样邻居数

    Returns:
        dict: {'AP': float, 'AUC': float}
    """
    model.eval()
    ap_list, auc_list = [], []

    for _, batch_data in enumerate(tqdm(loader, ncols=100, desc='Validation')):
        src = jt.array(batch_data.src)
        dst = jt.array(batch_data.dst)
        t = jt.array(batch_data.t)
        neg_dst = jt.array(batch_data.neg_dst)

        src_neighb_seq, _, src_neighb_interact_times = \
            neighbor_sampler.get_historical_neighbors_left(
                node_ids=src.numpy(),
                node_interact_times=t.numpy(),
                num_neighbors=num_neighbors)
        neighbor_num = (src_neighb_seq != 0).sum(axis=1)

        pos_item = jt.Var(dst).unsqueeze(1)
        neg_item = jt.Var(neg_dst).unsqueeze(1)
        test_dst = jt.cat([pos_item, neg_item], dim=1)

        dst_last_neighbor, _, dst_last_update_time = \
            neighbor_sampler.get_historical_neighbors_left(
                node_ids=test_dst.flatten().numpy(),
                node_interact_times=np.broadcast_to(
                    t.numpy()[:, np.newaxis],
                    (len(t), test_dst.shape[1])).flatten(),
                num_neighbors=1)
        dst_last_update_time = np.array(dst_last_update_time).reshape(
            len(test_dst), -1)
        dst_last_update_time[
            dst_last_neighbor.reshape(len(test_dst), -1) == 0] = -100000
        dst_last_update_time = jt.Var(dst_last_update_time)

        pos_score, neg_score = model.predict(
            src_neighb_seq=jt.Var(src_neighb_seq),
            src_neighb_seq_len=jt.Var(neighbor_num),
            src_neighb_interact_times=jt.Var(src_neighb_interact_times),
            cur_pred_times=jt.Var(t),
            test_dst=test_dst,
            dst_last_update_times=dst_last_update_time)

        y_true = np.concatenate(
            [np.ones_like(pos_score), np.zeros_like(neg_score)])
        y_score = np.concatenate([pos_score, neg_score.flatten()])
        ap_list.append(average_precision_score(y_true, y_score))
        auc_list.append(roc_auc_score(y_true, y_score))

    return {'AP': np.mean(ap_list), 'AUC': np.mean(auc_list)}


def predict_test(model, test_src, test_time, test_candidates,
                 neighbor_sampler, num_neighbors, batch_size=200):
    """对测试集进行预测，返回概率矩阵。

    Args:
        model: CRAFT 模型
        test_src: 测试源节点 (N,)
        test_time: 测试时间戳 (N,)
        test_candidates: 测试候选节点 (N, 100)
        neighbor_sampler: 邻居采样器
        num_neighbors: 采样邻居数
        batch_size: 推理批大小

    Returns:
        np.ndarray: (N, 100) 概率矩阵
    """
    model.eval()
    all_scores = []
    n = len(test_src)
    n_batches = (n + batch_size - 1) // batch_size

    for bi in tqdm(range(n_batches), ncols=100, desc='Testing'):
        s = bi * batch_size
        e = min((bi + 1) * batch_size, n)
        bs = test_src[s:e]
        bt = test_time[s:e]
        bc = test_candidates[s:e]

        seq, _, times = neighbor_sampler.get_historical_neighbors_left(
            node_ids=bs, node_interact_times=bt,
            num_neighbors=num_neighbors)
        nnum = (seq != 0).sum(axis=1)
        td = jt.Var(bc)

        _, _, dst_t = neighbor_sampler.get_historical_neighbors_left(
            node_ids=td.flatten().numpy(),
            node_interact_times=np.broadcast_to(
                bt[:, np.newaxis], (len(bt), td.shape[1])).flatten(),
            num_neighbors=1)
        dst_t = np.array(dst_t).reshape(len(td), -1)
        dst_t[np.array(
            _  # placeholder, see full implementation
        ).reshape(len(td), -1) == 0] = -100000
        dst_t = jt.Var(dst_t)

        seq_a = jt.Var(seq) - model.dst_min_idx + 1
        td_a = td - model.dst_min_idx + 1
        seq_a = jt.where(seq_a < 0, jt.zeros_like(seq_a), seq_a)

        logits = model.forward(seq_a, jt.Var(nnum), jt.Var(times),
                               jt.Var(bt), test_dst=td_a,
                               dst_last_update_times=dst_t)
        probs = jt.sigmoid(logits.squeeze(-1)).numpy()
        all_scores.append(probs)

    return np.vstack(all_scores)
