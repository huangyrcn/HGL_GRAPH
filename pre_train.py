import os
from time import time
import datetime
import torch

from util import get_dataset, act, mkdir
from model.GNN_model import GNN, CurvatureParam
from model.GRACE_model import GRACE


def pretrain(dataname, pretext, config, gpu, is_reduction=False):
    print(os.getcwd())
    path = os.path.join('./datasets', dataname)
    dataset = get_dataset(path, dataname)
    data = dataset[0]

    # if is_reduction:
    #     feature_reduce = SVDFeatureReduction(out_channels=100)
    #     data = feature_reduce(data)

    if torch.cuda.is_available():
        num_visible = torch.cuda.device_count()
        if num_visible >= 1:
            gpu = 0 if num_visible == 1 else int(gpu)
            device = torch.device(f'cuda:{gpu}')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device('cpu')
    data = data.to(device)

    # === Read configuration ===
    input_dim = data.x.shape[1]
    output_dim = int(config['output_dim'])
    num_proj_dim = int(config.get('num_proj_dim', output_dim))
    activation = act(config['activation'])
    learning_rate = float(config['learning_rate'])
    weight_decay = float(config.get('weight_decay', 0.0))
    num_epochs = int(config.get('num_epochs', 1000))
    tau = float(config.get('tau', 0.5))
    gnn_type = config['gnn_type']
    num_layers = int(config['num_layers'])
    drop_edge_rate = float(config['drop_edge_rate'])
    drop_feature_rate = float(config['drop_feature_rate'])

    # === Hyperbolic switch and learnable curvature ===
    hyperbolic_backbone = bool(config.get('hyperbolic_backbone', True))
    init_c = float(config.get('curvature', 1.0))
    learnable_c = bool(config.get('learnable_curvature', True))
    min_c = float(config.get('min_curvature', 1e-4))
    max_c = float(config.get('max_curvature', 10.0))
    curv_param = CurvatureParam(init_c=init_c, min_c=min_c, max_c=max_c, learnable=learnable_c).to(device)

    # === Backbone and pretraining model ===
    gnn = GNN(input_dim, output_dim, activation, gnn_type, num_layers,
              hyperbolic=hyperbolic_backbone, curv=curv_param).to(device)

    if pretext == 'GRACE':
        pretrain_model = GRACE(gnn, output_dim, num_proj_dim,
                               drop_edge_rate, drop_feature_rate, tau,
                               hyperbolic=hyperbolic_backbone, curv=curv_param).to(device)
    else:
        raise NotImplementedError(f'Unsupported pretext: {pretext}')

    if hyperbolic_backbone:
        print(f'[Pretrain] Using Lorentz H^d with learnable curvature, init c={init_c}')

    pre_trained_model_path = './pre_trained_gnn/'
    mkdir(pre_trained_model_path)

    # 1. Get current timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    # 2. Build new filename with hyperbolic info and timestamp
    model_filename = "{}.{}.{}.hyp_{}.{}.{}.pth".format(
        dataname, 
        pretext, 
        gnn_type, 
        hyperbolic_backbone, 
        is_reduction, 
        timestamp
    )
    model_path = os.path.join(pre_trained_model_path, model_filename)

    # === Optimizer (smaller LR for curvature for stability) ===
    base_lr = learning_rate
    params_main = [p for n, p in pretrain_model.named_parameters() if 'raw_c' not in n]
    params_c    = [pretrain_model.gnn.curv.raw_c]
    optimizer = torch.optim.Adam([
        {"params": params_main, "lr": base_lr, "weight_decay": weight_decay},
        {"params": params_c,    "lr": base_lr * 0.1, "weight_decay": 0.0},
    ])

    # === Training ===
    print("pre-training.")
    start = time()
    prev = start
    min_loss = 1e9

    for epoch in range(1, num_epochs + 1):
        pretrain_model.train()
        optimizer.zero_grad()
        loss = pretrain_model.compute_loss(data.x, data.edge_index)
        loss.backward()
        optimizer.step()

        now = time()
        print(f'(T) | Epoch={epoch:03d}, loss={loss:.4f}, c={curv_param.get().item():.6f}, this {now - prev:.2f}s, total {now - start:.2f}s')
        prev = now

        if min_loss > loss.item():
            min_loss = loss.item()
            torch.save(pretrain_model.gnn.state_dict(), model_path)
            print(f"+++ model saved ! {model_filename}")

    print("=== Final ===")