"""CRAFT 模型封装

基于 JittorGeometric 的 CRAFT 模型，用于时序图链接预测。
"""

import jittor as jt
from jittor_geometric.nn.models.craft import CRAFT as _CRAFT


def build_model(node_size, num_neighbors, config):
    """构建 CRAFT 模型。

    Args:
        node_size: 总节点数
        num_neighbors: 最大邻居序列长度
        config: 配置字典，包含 hidden_size, n_layers, n_heads, dropout, loss_type

    Returns:
        CRAFT 模型实例
    """
    model = _CRAFT(
        n_layers=config.get('n_layers', 2),
        n_heads=config.get('n_heads', 2),
        hidden_size=config.get('hidden_size', 64),
        hidden_dropout_prob=config.get('dropout', 0.1),
        attn_dropout_prob=config.get('dropout', 0.1),
        hidden_act='gelu',
        layer_norm_eps=1e-12,
        initializer_range=0.02,
        n_nodes=node_size,
        max_seq_length=num_neighbors,
        loss_type=config.get('loss_type', 'BPR'),
        use_pos=True,
        input_cat_time_intervals=False,
        output_cat_time_intervals=True,
        output_cat_repeat_times=True,
        num_output_layer=1,
        emb_dropout_prob=config.get('dropout', 0.1),
        skip_connection=True,
    )
    return model
