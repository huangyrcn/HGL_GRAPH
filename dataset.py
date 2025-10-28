import json
import torch
import numpy as np
import pickle as pkl
import torch.nn.functional as F
from numpy.random import RandomState
from collections import defaultdict
from torch_geometric.data import Data


class Dataset:
    def __init__(self, name, args):
        self.dataset_name = name
        self.args = args
        self.tagset = None

        all_graphs, label_dict, tagset = load_data(self.dataset_name, True)
        self.tagset = tagset

        with open("datasets/{}/train_test_classes.json".format(args.dataset_name), "r") as f:
            all_class_splits = json.load(f)
            self.train_classes = all_class_splits["train"]
            self.test_classes = all_class_splits["test"]

        train_classes_mapping = {cl: i for i, cl in enumerate(self.train_classes)}
        test_classes_mapping = {cl: i for i, cl in enumerate(self.test_classes)}

        self.train_classes_num = len(train_classes_mapping)
        self.test_classes_num = len(test_classes_mapping)

        train_graphs = []
        test_graphs = []
        for g in all_graphs:
            orig_label = int(g.y.item())
            if orig_label in self.train_classes:
                new_label = train_classes_mapping[orig_label]
                g.y = torch.tensor([new_label], dtype=torch.long)
                train_graphs.append(g)
            elif orig_label in self.test_classes:
                new_label = test_classes_mapping[orig_label]
                g.y = torch.tensor([new_label], dtype=torch.long)
                test_graphs.append(g)

        np.random.shuffle(train_graphs)
        self.train_tasks = defaultdict(list)
        for g in train_graphs:
            self.train_tasks[int(g.y.item())].append(g)
        self.train_graphs = train_graphs

        np.random.shuffle(test_graphs)
        self.test_tasks = defaultdict(list)
        for g in test_graphs:
            self.test_tasks[int(g.y.item())].append(g)
        self.test_graphs = test_graphs

        # Generate all evaluation tasks
        self.eval_tasks = []
        query_data = []
        for label in range(self.test_classes_num):
            for g in self.test_tasks[label][self.args.K_shot:]:
                query_data.append((g, label))

        rd = RandomState(0)
        rd.shuffle(query_data)

        # N_way 使用所有测试类别
        num_tasks = len(query_data) // (self.test_classes_num * self.args.query_size)
        for task_idx in range(num_tasks):
            support_graphs = []
            support_labels = []
            query_batch = []
            query_labels = []

            for label in range(self.test_classes_num):
                support_graphs.extend(self.test_tasks[label][:self.args.K_shot])
                support_labels.extend([label] * self.args.K_shot)

            # 从打乱的 query_data 中取出这个 task 的数据
            start = task_idx * self.test_classes_num * self.args.query_size
            end = start + self.test_classes_num * self.args.query_size
            for g, label in query_data[start:end]:
                query_batch.append(g)
                query_labels.append(label)

            self.eval_tasks.append({
                'support_graphs': support_graphs,
                'support_labels': support_labels,
                'query_graphs': query_batch,
                'query_labels': query_labels
            })


def load_data(dataset, degree_as_tag):
    print('loading data')

    if dataset in ['Letter_high', 'ENZYMES', 'Reddit', 'TRIANGLES']:
        data_list = []
        label_dict = {}
        feat_dict = {}

        with open('datasets/%s/%s.txt' % (dataset, dataset), 'r') as f:
            n_g = int(f.readline().strip())
            for i in range(n_g):
                row = f.readline().strip().split()
                n, l = [int(w) for w in row]
                if not l in label_dict:
                    label_dict[l] = len(label_dict)

                edges = []
                node_tags = []
                for j in range(n):
                    row = f.readline().strip().split()
                    tmp = int(row[1]) + 2
                    row = [int(w) for w in row[:tmp]]
                    if not row[0] in feat_dict:
                        feat_dict[row[0]] = len(feat_dict)
                    node_tags.append(feat_dict[row[0]])

                    for k in range(2, len(row)):
                        edges.append([j, row[k]])

                data_list.append((edges, node_tags, l, n))

        if degree_as_tag:
            # Recalculate node_tags based on degree
            for idx, (edges, node_tags, l, n) in enumerate(data_list):
                degrees = [0] * n
                for i, j in edges:
                    degrees[i] += 1
                    degrees[j] += 1
                data_list[idx] = (edges, degrees, l, n)

        # Build tagset
        tagset = set()
        for edges, node_tags, l, n in data_list:
            tagset.update(node_tags)
        tagset = sorted(list(tagset))
        tag2index = {tag: i for i, tag in enumerate(tagset)}

        # Convert to PyG Data
        pyg_list = []
        for edges, node_tags, l, n in data_list:
            edge_index = torch.tensor([[e[0] for e in edges] + [e[1] for e in edges],
                                      [e[1] for e in edges] + [e[0] for e in edges]], dtype=torch.long)
            x = torch.zeros(n, len(tagset))
            x[range(n), [tag2index[tag] for tag in node_tags]] = 1

            data = Data(x=x, edge_index=edge_index, y=torch.tensor([l], dtype=torch.long))
            pyg_list.append(data)

        print('# classes: %d' % len(label_dict))
        print('# maximum node tag: %d' % len(tagset))
        print("# data: %d" % len(pyg_list), "\n")

        return pyg_list, label_dict, tagset

    elif dataset in ['R52', 'COIL']:
        print(dataset)
        node_attribures = pkl.load(open('datasets/{}/{}_node_attributes.pickle'.format(dataset, dataset), 'rb'))
        train_set = pkl.load(open('datasets/{}/{}_train_set.pickle'.format(dataset, dataset), 'rb'))
        val_set = pkl.load(open('datasets/{}/{}_val_set.pickle'.format(dataset, dataset), 'rb'))
        test_set = pkl.load(open('datasets/{}/{}_test_set.pickle'.format(dataset, dataset), 'rb'))

        pyg_list = []
        for sets in [train_set, val_set, test_set]:
            graph2nodes = sets["graph2nodes"]
            graph2edges = sets['graph2edges']
            label2graphs = sets['label2graphs']
            for label, graphs in label2graphs.items():
                for graph_id in graphs:
                    node_mapping = {}
                    for node in graph2nodes[graph_id]:
                        node_mapping[node] = len(node_mapping)

                    edges = [[node_mapping[e[0]], node_mapping[e[1]]] for e in graph2edges[graph_id]]
                    edge_index = torch.tensor([[e[0] for e in edges] + [e[1] for e in edges],
                                              [e[1] for e in edges] + [e[0] for e in edges]], dtype=torch.long)

                    x = torch.FloatTensor(node_attribures[graph2nodes[graph_id]])
                    if dataset == 'R52':
                        x = x.unsqueeze(-1)

                    data = Data(x=x, edge_index=edge_index, y=torch.tensor([label], dtype=torch.long))
                    pyg_list.append(data)

        print("# data: %d" % len(pyg_list), "\n")
        return pyg_list, None, None

    elif dataset == 'ogbg-ppa':
        from ogb.graphproppred import GraphPropPredDataset
        ogb_dataset = GraphPropPredDataset(name=dataset)

        pyg_list = []
        for i in range(len(ogb_dataset)):
            graph, label = ogb_dataset[i]

            edge_index = torch.LongTensor(graph['edge_index'])
            x = torch.FloatTensor(graph['node_feat'])

            data = Data(x=x, edge_index=edge_index, y=torch.tensor(label, dtype=torch.long))
            pyg_list.append(data)

        tagset = [i for i in range(37)]
        return pyg_list, {i: i for i in range(37)}, tagset
