# HGL-Hyperbolic Graph LoRA

> [!WARNING]
> 本仓库已于 2026-08-20 归档。它是早期实验代码快照，没有形成经过完整基线、重复实验或
> 统计检验支持的论文结论，不应被视为已验证的方法发布。

## Requirements
```
python==3.11.5
torch==2.1.0
cuda==12.1
numpy==1.26.0
torch_geometric==2.4.0
```

## How to Run
You can easily run our code by

```
# Pre-training
 python main.py --is_pretrain True --is_transfer False --pretrain_dataset CiteSeer

# Fine-tuning
python main.py --is_transfer True --pretrained_model_name /path/to/[pretrained_model].pth

```
