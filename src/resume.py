"""
断点续训脚本：从已保存的 checkpoint 继续训练 dataset2
用法: python resume_dataset2.py
自动检测最新 checkpoint，加载后继续训练
"""
import os, sys, math, time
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
from jittor_geometric.dataloader.temporal_dataloader import TemporalDataLoader, get_neighbor_sampler
import argparse

jt.flags.use_cuda = 1


def adjust_lr(optimizer, step, schedule):
    warmup_steps = schedule['warmup_steps']
    total_steps = schedule['total_steps']
    base_lr = schedule['base_lr']
    min_lr = schedule['min_lr']
    if step < warmup_steps:
        lr = base_lr * float(step + 1) / float(max(1, warmup_steps))
    else:
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def test_val(model, loader, full_neighbor_sampler, num_neighbors):
    model.eval()
    ap_list, auc_list = [], []
    for _, batch_data in enumerate(tqdm(loader, ncols=120, desc='Validation')):
        src = jt.array(batch_data.src); dst = jt.array(batch_data.dst); t = jt.array(batch_data.t)
        neg_dst = jt.array(batch_data.neg_dst)
        src_neighb_seq, _, src_neighb_interact_times = full_neighbor_sampler.get_historical_neighbors_left(
            node_ids=src.numpy(), node_interact_times=t.numpy(), num_neighbors=num_neighbors)
        neighbor_num = (src_neighb_seq != 0).sum(axis=1)
        pos_item = jt.Var(dst).unsqueeze(1); neg_item = jt.Var(neg_dst).unsqueeze(1)
        test_dst = jt.cat([pos_item, neg_item], dim=1)
        dst_last_neighbor, _, dst_last_update_time = full_neighbor_sampler.get_historical_neighbors_left(
            node_ids=test_dst.flatten().numpy(),
            node_interact_times=np.broadcast_to(t.numpy()[:, np.newaxis], (len(t), test_dst.shape[1])).flatten(),
            num_neighbors=1)
        dst_last_update_time = np.array(dst_last_update_time).reshape(len(test_dst), -1)
        dst_last_update_time[dst_last_neighbor.reshape(len(test_dst), -1) == 0] = -100000
        dst_last_update_time = jt.Var(dst_last_update_time)
        pos_score, neg_score = model.predict(
            src_neighb_seq=jt.Var(src_neighb_seq), src_neighb_seq_len=jt.Var(neighbor_num),
            src_neighb_interact_times=jt.Var(src_neighb_interact_times), cur_pred_times=jt.Var(t),
            test_dst=test_dst, dst_last_update_times=dst_last_update_time)
        y_true = np.concatenate([np.ones_like(pos_score), np.zeros_like(neg_score)])
        y_score = np.concatenate([pos_score, neg_score.flatten()])
        ap_list.append(average_precision_score(y_true, y_score))
        auc_list.append(roc_auc_score(y_true, y_score))
    return {'AP': np.mean(ap_list), 'AUC': np.mean(auc_list)}


def train(model, optimizer, schedule, train_loader, val_loader, full_neighbor_sampler,
          num_neighbors, num_epochs, save_path, dataset_name, early_stop_patience=10, start_epoch=0):
    best_ap = 0
    patience_counter = 0
    global_step = 0
	
    for epoch in range(num_epochs):
        actual_epoch = start_epoch + epoch
        model.train()
        train_losses = []
        train_tqdm = tqdm(train_loader, ncols=120, desc=f'Epoch {actual_epoch+1}')
        for batch_data in train_tqdm:
            adjust_lr(optimizer, global_step, schedule)
            src = jt.array(batch_data.src); dst = jt.array(batch_data.dst); t = jt.array(batch_data.t)
            neg_dst = jt.array(batch_data.neg_dst)
            src_neighb_seq, _, src_neighb_interact_times = full_neighbor_sampler.get_historical_neighbors_left(
                node_ids=src.numpy(), node_interact_times=t.numpy(), num_neighbors=num_neighbors)
            neighbor_num = (src_neighb_seq != 0).sum(axis=1)
            if neighbor_num.sum() == 0: continue
            pos_item = jt.Var(dst).unsqueeze(-1); neg_item = jt.Var(neg_dst).unsqueeze(-1)
            test_dst = jt.cat([pos_item, neg_item], dim=-1)
            dst_last_neighbor, _, dst_last_update_time = full_neighbor_sampler.get_historical_neighbors_left(
                node_ids=test_dst.flatten().numpy(),
                node_interact_times=np.broadcast_to(t.numpy()[:, np.newaxis], (len(t), test_dst.shape[1])).flatten(),
                num_neighbors=1)
            dst_last_update_time = np.array(dst_last_update_time).reshape(len(test_dst), -1)
            dst_last_update_time[dst_last_neighbor.reshape(len(test_dst), -1) == 0] = -100000
            dst_last_update_time = jt.Var(dst_last_update_time)
            loss, _, _ = model.calculate_loss(
                src_neighb_seq=jt.Var(src_neighb_seq), src_neighb_seq_len=jt.Var(neighbor_num),
                src_neighb_interact_times=jt.Var(src_neighb_interact_times), cur_pred_times=jt.Var(t),
                test_dst=test_dst, dst_last_update_times=dst_last_update_time)
            optimizer.zero_grad(); optimizer.step(loss); jt.sync_all()
            train_losses.append(loss.item()); global_step += 1
            train_tqdm.set_description(f'Epoch {actual_epoch+1}, loss: {loss.item():.4f}')

        print(f'Epoch {actual_epoch+1}, Train Loss: {np.mean(train_losses):.4f}')
        val_res = test_val(model, val_loader, full_neighbor_sampler, num_neighbors)
        print(f'Epoch {actual_epoch+1}, Val: {val_res}')
        current_ap = val_res['AP']
        if current_ap > best_ap:
            best_ap = current_ap; patience_counter = 0
            jt.save(model.state_dict(), f'{save_path}/{dataset_name}_CRAFT_best.pkl')
            print(f'  -> New best AP: {best_ap:.6f}')
        else:
            patience_counter += 1
            print(f'  -> No improvement ({patience_counter}), best AP: {best_ap:.6f}')
        jt.save(model.state_dict(), f'{save_path}/{dataset_name}_CRAFT.pkl')
        if patience_counter >= early_stop_patience:
            print(f'Early stopping at epoch {actual_epoch+1}, best AP: {best_ap:.6f}')
            break
    return best_ap


def test_competition(model, test_src, test_time, test_candidates, full_neighbor_sampler,
                     num_neighbors, batch_size=200):
    model.eval()
    all_scores = []
    num_samples = len(test_src)
    num_batches = (num_samples + batch_size - 1) // batch_size
    for batch_idx in tqdm(range(num_batches), ncols=120, desc='Testing'):
        start = batch_idx * batch_size; end = min((batch_idx + 1) * batch_size, num_samples)
        batch_src = test_src[start:end]; batch_time = test_time[start:end]; batch_cand = test_candidates[start:end]
        src_neighb_seq, _, src_neighb_interact_times = full_neighbor_sampler.get_historical_neighbors_left(
            node_ids=batch_src, node_interact_times=batch_time, num_neighbors=num_neighbors)
        neighbor_num = (src_neighb_seq != 0).sum(axis=1)
        test_dst = jt.Var(batch_cand)
        dst_last_neighbor, _, dst_last_update_time = full_neighbor_sampler.get_historical_neighbors_left(
            node_ids=test_dst.flatten().numpy(),
            node_interact_times=np.broadcast_to(batch_time[:, np.newaxis], (len(batch_time), test_dst.shape[1])).flatten(),
            num_neighbors=1)
        dst_last_update_time = np.array(dst_last_update_time).reshape(len(test_dst), -1)
        dst_last_update_time[dst_last_neighbor.reshape(len(test_dst), -1) == 0] = -100000
        dst_last_update_time = jt.Var(dst_last_update_time)
        src_neighb_seq_adj = jt.Var(src_neighb_seq) - model.dst_min_idx + 1
        test_dst_adj = test_dst - model.dst_min_idx + 1
        src_neighb_seq_adj = jt.where(src_neighb_seq_adj < 0, jt.zeros_like(src_neighb_seq_adj), src_neighb_seq_adj)
        logits = model.forward(src_neighb_seq_adj, jt.Var(neighbor_num), jt.Var(src_neighb_interact_times),
                               jt.Var(batch_time), test_dst=test_dst_adj, dst_last_update_times=dst_last_update_time)
        probs = jt.sigmoid(logits.squeeze(-1)).numpy()
        all_scores.append(probs)
    return np.vstack(all_scores)


# ====== Main ======
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--hidden_size', type=int, default=96)
parser.add_argument('--n_layers', type=int, default=2)
parser.add_argument('--n_heads', type=int, default=2)
parser.add_argument('--num_neighbors', type=int, default=24)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--warmup_epochs', type=int, default=3)
parser.add_argument('--early_stop', type=int, default=10)
parser.add_argument('--start_epoch', type=int, default=0, help='Starting epoch number (for resume)')
args = parser.parse_args()

dataset = 'dataset2'
data_dir = './data'
save_dir = './saved_models_improved'
output_dir = data_dir

print('=' * 80)
print(f'RESUME Training - Dataset: {dataset}')
print(f'  Start epoch: {args.start_epoch}, Remaining epochs: {args.epochs}')
print(f'  hidden={args.hidden_size}, layers={args.n_layers}, heads={args.n_heads}')
print('=' * 80)

# Load data
df = pd.read_csv(f'{data_dir}/{dataset}/train.csv')
test_df = pd.read_csv(f'{data_dir}/{dataset}/test.csv')
src_np = df['src'].values.astype(np.int32)
dst_np = df['dst'].values.astype(np.int32)
t_np = df['time'].values.astype(np.int32)
edge_ids_np = np.arange(len(df), dtype=np.int32) + 1

test_src = test_df['src'].values.astype(np.int32)
test_time = test_df['time'].values.astype(np.int32)
test_candidates = test_df.iloc[:, 2:].values.astype(np.int32)

num_total = len(df)
num_val = int(num_total * 0.15)
num_train = num_total - num_val

train_data = TemporalData(
    src=jt.Var(src_np[:num_train]), dst=jt.Var(dst_np[:num_train]),
    t=jt.Var(t_np[:num_train]), edge_ids=jt.Var(edge_ids_np[:num_train]))
val_data = TemporalData(
    src=jt.Var(src_np[num_train:]), dst=jt.Var(dst_np[num_train:]),
    t=jt.Var(t_np[num_train:]), edge_ids=jt.Var(edge_ids_np[num_train:]))
full_data = TemporalData(
    src=jt.Var(src_np), dst=jt.Var(dst_np), t=jt.Var(t_np), edge_ids=jt.Var(edge_ids_np))

train_loader = TemporalDataLoader(train_data, batch_size=args.batch_size, neg_sampling_ratio=1.0)
val_loader = TemporalDataLoader(val_data, batch_size=args.batch_size, neg_sampling_ratio=1.0)
full_neighbor_sampler = get_neighbor_sampler(full_data, 'recent', seed=1)

max_node = max(int(src_np.max()), int(dst_np.max()), int(test_candidates.max()))
node_size = max_node + 1
dst_min = min(int(dst_np.min()), int(test_candidates.min()))
src_min = int(src_np.min())

model = CRAFT(
    n_layers=args.n_layers, n_heads=args.n_heads, hidden_size=args.hidden_size,
    hidden_dropout_prob=0.1, attn_dropout_prob=0.1,
    hidden_act='gelu', layer_norm_eps=1e-12, initializer_range=0.02,
    n_nodes=node_size, max_seq_length=args.num_neighbors,
    loss_type='BPR', use_pos=True,
    input_cat_time_intervals=False, output_cat_time_intervals=True,
    output_cat_repeat_times=True, num_output_layer=1,
    emb_dropout_prob=0.1, skip_connection=True)
model.set_min_idx(src_min, dst_min)

# Load checkpoint
ckpt_path = f'{save_dir}/{dataset}_CRAFT.pkl'
if os.path.exists(ckpt_path):
    model.load_state_dict(jt.load(ckpt_path))
    print(f'✅ Loaded checkpoint from {ckpt_path}')
    mtime = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(ckpt_path)))
    print(f'   Saved at: {mtime}')
else:
    print(f'⚠️  No checkpoint found at {ckpt_path}, starting from scratch')

optimizer = jt.nn.Adam(list(model.parameters()), lr=args.lr)
steps_per_epoch = len(train_loader)
total_steps = steps_per_epoch * args.epochs
warmup_steps = steps_per_epoch * args.warmup_epochs
lr_schedule = {
    'warmup_steps': warmup_steps, 'total_steps': total_steps,
    'base_lr': args.lr, 'min_lr': 1e-6,
}
print(f'LR Schedule: warmup={warmup_steps}, total={total_steps}')

os.makedirs(save_dir, exist_ok=True)

print(f'\nTraining {args.epochs} epochs from epoch {args.start_epoch}...')
best_ap = train(model, optimizer, lr_schedule, train_loader, val_loader, full_neighbor_sampler,
                args.num_neighbors, args.epochs, save_dir, dataset, args.early_stop, args.start_epoch)

print('\nGenerating predictions...')
best_model_path = f'{save_dir}/{dataset}_CRAFT_best.pkl'
if os.path.exists(best_model_path):
    model.load_state_dict(jt.load(best_model_path))
else:
    model.load_state_dict(jt.load(f'{save_dir}/{dataset}_CRAFT.pkl'))

scores = test_competition(model, test_src, test_time, test_candidates, full_neighbor_sampler,
                          args.num_neighbors, args.batch_size)
print(f'Scores shape: {scores.shape}, range: [{scores.min():.6f}, {scores.max():.6f}]')

output_file = f'{output_dir}/{dataset}/{dataset}_result.csv'
os.makedirs(osp.dirname(output_file), exist_ok=True)
with open(output_file, 'w') as f:
    for row in scores:
        f.write(','.join([f'{p:.8f}' for p in row]) + '\n')
print(f'Saved to {output_file}')
print('DONE')
