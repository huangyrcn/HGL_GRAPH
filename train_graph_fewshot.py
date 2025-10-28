"""
Few-shot Graph Classification with Hyperbolic GRACE
使用 Hydra 管理配置
"""
import random
from time import time

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from dataset import Dataset
from util import act, lorentz_logmap0
from model.GNN_model import GNN, CurvatureParam
from model.GRACE_model import GRACE


def pretrain_grace(dataset, cfg, device):
    """GRACE 预训练"""
    print(f"\n{'='*60}\nGRACE 预训练\n{'='*60}")

    train_loader = DataLoader(
        dataset.train_graphs,  # 直接使用 PyG Data 列表
        batch_size=cfg.batch_size, shuffle=True
    )
    input_dim = dataset.train_graphs[0].x.shape[1]

    curv_param = CurvatureParam(cfg.curvature, cfg.min_curvature, cfg.max_curvature,
                                cfg.learnable_curvature).to(device)
    gnn = GNN(input_dim, cfg.hidden_dim, act(cfg.activation), cfg.gnn_type,
              cfg.num_layers, hyperbolic=cfg.hyperbolic_backbone, curv=curv_param).to(device)
    grace = GRACE(gnn, cfg.hidden_dim, cfg.proj_dim, cfg.drop_edge_rate,
                  cfg.drop_feature_rate, cfg.tau, cfg.hyperbolic_backbone,
                  curv_param, graph_mode=True).to(device)

    params = [p for n, p in grace.named_parameters() if 'raw_c' not in n]
    optimizer = torch.optim.Adam([
        {"params": params, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
        {"params": [curv_param.raw_c], "lr": cfg.learning_rate * 0.1, "weight_decay": 0.0}
    ])

    print(f"训练: {len(train_loader.dataset)} 图, {cfg.pretrain_epochs} epochs")
    start, best_loss, patience_counter = time(), 1e9, 0
    patience = cfg.patience

    for epoch in range(1, cfg.pretrain_epochs + 1):
        grace.train()
        epoch_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = grace.compute_loss(batch.x, batch.edge_index, batch.batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | c: {curv_param.get().item():.4f} | {time()-start:.1f}s")

        if patience_counter >= patience:
            print(f"早停 @ Epoch {epoch} (patience={patience})")
            break

    print(f"完成！最佳损失: {best_loss:.4f}")
    return gnn, curv_param


def meta_test_fewshot(gnn, curv_param, dataset, cfg, device):
    """Few-shot 评估"""
    print(f"\n{'='*60}\nFew-shot: {dataset.test_classes_num}-way {cfg.K_shot}-shot, {len(dataset.eval_tasks)} eps\n{'='*60}")

    gnn.eval()
    all_acc = []

    for ep, task in enumerate(dataset.eval_tasks):
        if not task['query_graphs']:
            continue

        # 提取图特征
        def get_emb(graphs):
            batch = Batch.from_data_list(graphs).to(device)  # 直接使用 PyG Data
            with torch.no_grad():
                emb = gnn.forward_graph(batch.x, batch.edge_index, batch.batch, 'mean')
                if cfg.hyperbolic_backbone:
                    emb = lorentz_logmap0(emb, curv_param.get())
            return emb

        s_emb = get_emb(task['support_graphs'])
        s_labels = torch.tensor(task['support_labels'], dtype=torch.long).to(device)

        # 训练分类器
        cls = nn.Linear(s_emb.shape[1], dataset.test_classes_num).to(device)
        opt = torch.optim.Adam(cls.parameters(), lr=cfg.lr_finetune)
        cls.train()
        for _ in range(cfg.adaptation_steps):
            opt.zero_grad()
            F.cross_entropy(cls(s_emb), s_labels).backward()
            opt.step()

        # 测试
        cls.eval()
        q_emb = get_emb(task['query_graphs'])
        q_labels = torch.tensor(task['query_labels'], dtype=torch.long).to(device)
        acc = (cls(q_emb).argmax(1) == q_labels).float().mean().item()
        all_acc.append(acc)

        if ep % 10 == 0:
            print(f"Ep {ep+1} | {acc:.3f} | Avg {sum(all_acc)/len(all_acc):.3f}")

    mean, std = sum(all_acc)/len(all_acc), torch.tensor(all_acc).std().item()
    print(f"{'='*60}\n结果: {mean:.4f} ± {std:.4f}\n{'='*60}")
    return mean, std


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    """主训练流程"""
    print(OmegaConf.to_yaml(cfg))

    # Device
    device = torch.device(f'cuda:{cfg.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 随机种子
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)

    # 构造 dataset args
    class DatasetArgs:
        def __init__(self, dataset_name, cfg):
            self.dataset_name = dataset_name
            self.K_shot = cfg.K_shot
            self.query_size = cfg.query_size

    dataset_args = DatasetArgs(cfg.dataset_name, cfg)
    dataset = Dataset(cfg.dataset_name, dataset_args)
    print(f"\n训练图: {len(dataset.train_graphs)}")
    print(f"测试类别: {dataset.test_classes_num}")

    # 阶段1: GRACE 预训练
    if cfg.do_pretrain:
        gnn, curv_param = pretrain_grace(dataset, cfg, device)
    else:
        raise NotImplementedError("暂不支持加载预训练模型，请运行 --do_pretrain")

    # 阶段2: Few-shot 评估
    if cfg.do_eval:
        meta_test_fewshot(gnn, curv_param, dataset, cfg, device)


if __name__ == '__main__':
    main()
