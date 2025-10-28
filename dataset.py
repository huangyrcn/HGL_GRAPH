import json
import torch
import numpy as np
import pickle as pkl
from collections import defaultdict


class Dataset:
    def __init__(self, name, args):
        self.dataset_name = name
        self.args = args
        self.train_graphs = []
        self.test_graphs = []

        all_graphs, label_dict, tagset = load_data(self.dataset_name, True)
        self.tagset = tagset

        with open(f"datasets/{args.dataset_name}/train_test_classes.json") as f:
            all_class_splits = json.load(f)
            self.train_classes = all_class_splits["train"]
            self.test_classes = all_class_splits["test"]

        train_classes_mapping = {cl: i for i, cl in enumerate(self.train_classes)}
        test_classes_mapping = {cl: i for i, cl in enumerate(self.test_classes)}
        self.train_classes_num = len(train_classes_mapping)
        self.test_classes_num = len(test_classes_mapping)

        for g in all_graphs:
            if g.label in self.train_classes:
                g.label = train_classes_mapping[int(g.label)]
                self.train_graphs.append(g)
            if g.label in self.test_classes:
                g.label = test_classes_mapping[int(g.label)]
                self.test_graphs.append(g)

        np.random.shuffle(self.train_graphs)
        np.random.shuffle(self.test_graphs)

        self.train_tasks = defaultdict(list)
        for graph in self.train_graphs:
            self.train_tasks[graph.label].append(graph)

        self.test_tasks = defaultdict(list)
        for graph in self.test_graphs:
            self.test_tasks[graph.label].append(graph)

        self.test_episodes = []
        self._generate_test_episodes()

    def _generate_test_episodes(self):
        """预生成测试任务"""
        test_class_list = list(range(self.test_classes_num))

        # 检查数据充足性
        for c in test_class_list:
            if len(self.test_tasks[c]) < self.args.K_shot:
                raise ValueError(f"Class {c} 样本数不足 K_shot={self.args.K_shot}")

        # 构建query pool
        query_pools = {c: list(self.test_tasks[c])[self.args.K_shot:] for c in test_class_list}
        min_query = min(len(query_pools[c]) for c in test_class_list)
        max_episodes = min_query // self.args.query_size if min_query >= self.args.query_size else 0

        print(f"\n{'='*60}\n预生成测试任务:")
        for c in test_class_list:
            print(f"  Class {c}: support={self.args.K_shot}, query={len(query_pools[c])}")
        print(f"  Episodes: {max_episodes}\n{'='*60}\n")

        if max_episodes == 0:
            print("警告: 数据不足，无法生成episode")
            return

        # 生成episodes
        for ep in range(max_episodes):
            task = {'support_graphs': [], 'support_labels': [],
                   'query_graphs': [], 'query_labels': []}

            for c in test_class_list:
                # Support set
                for g in list(self.test_tasks[c])[:self.args.K_shot]:
                    task['support_graphs'].append(g)
                    task['support_labels'].append(c)
                # Query set
                start = ep * self.args.query_size
                for g in query_pools[c][start:start + self.args.query_size]:
                    task['query_graphs'].append(g)
                    task['query_labels'].append(c)

            self.test_episodes.append(task)


class Graph:
    def __init__(self, label):
        self.label = label
        self.node_features = None
        self.edge_mat = None


def load_data(dataset, degree_as_tag):
    print('loading data')

    if dataset in ['Letter_high', 'ENZYMES', 'Reddit', 'TRIANGLES']:
        g_list = []
        label_dict = {}
        feat_dict = {}

        with open(f'datasets/{dataset}/{dataset}.txt') as f:
            n_g = int(f.readline().strip())
            for i in range(n_g):
                row = f.readline().strip().split()
                n, l = [int(w) for w in row]
                if l not in label_dict:
                    label_dict[l] = len(label_dict)

                node_tags = []
                edges = []
                for j in range(n):
                    row = f.readline().strip().split()
                    tmp = int(row[1]) + 2
                    row = [int(w) for w in row[:tmp]]
                    if row[0] not in feat_dict:
                        feat_dict[row[0]] = len(feat_dict)
                    node_tags.append(feat_dict[row[0]])
                    for k in range(2, len(row)):
                        edges.append([j, row[k]])

                # 双向边
                edges.extend([[j, i] for i, j in edges])

                graph = Graph(l)
                graph.edge_mat = torch.LongTensor(edges).transpose(0, 1) if edges else torch.zeros((2, 0), dtype=torch.long)
                graph.node_tags = node_tags
                g_list.append(graph)

        if degree_as_tag:
            for graph in g_list:
                degree_count = torch.zeros(len(graph.node_tags), dtype=torch.long)
                if graph.edge_mat.shape[1] > 0:
                    for node in graph.edge_mat[0]:
                        degree_count[node] += 1
                graph.node_tags = degree_count.tolist()

        tagset = set()
        for graph in g_list:
            tagset = tagset.union(set(graph.node_tags))

        tagset = list(tagset)
        tag2index = {tag: i for i, tag in enumerate(tagset)}

        for graph in g_list:
            graph.node_features = torch.zeros(len(graph.node_tags), len(tagset))
            graph.node_features[range(len(graph.node_tags)), [tag2index[tag] for tag in graph.node_tags]] = 1

        print(f'# classes: {len(label_dict)}')
        print(f'# max node tag: {len(tagset)}')
        print(f'# data: {len(g_list)}\n')

        return g_list, label_dict, tagset

    elif dataset in ['R52', 'COIL']:
        node_attribures = pkl.load(open(f'datasets/{dataset}/{dataset}_node_attributes.pickle', 'rb'))
        train_set = pkl.load(open(f'datasets/{dataset}/{dataset}_train_set.pickle', 'rb'))
        val_set = pkl.load(open(f'datasets/{dataset}/{dataset}_val_set.pickle', 'rb'))
        test_set = pkl.load(open(f'datasets/{dataset}/{dataset}_test_set.pickle', 'rb'))

        g_list = []
        for sets in [train_set, val_set, test_set]:
            for label, graphs in sets['label2graphs'].items():
                for graph_id in graphs:
                    node_mapping = {node: i for i, node in enumerate(sets["graph2nodes"][graph_id])}

                    edges = [[node_mapping[e[0]], node_mapping[e[1]]] for e in sets['graph2edges'][graph_id]]
                    edges.extend([[j, i] for i, j in edges])

                    graph = Graph(label)
                    graph.edge_mat = torch.LongTensor(edges).transpose(0, 1) if edges else torch.zeros((2, 0), dtype=torch.long)
                    graph.node_features = torch.FloatTensor(node_attribures[sets["graph2nodes"][graph_id]])
                    if dataset == 'R52':
                        graph.node_features = graph.node_features.unsqueeze(-1)

                    g_list.append(graph)

        print(f"# data: {len(g_list)}\n")
        return g_list, None, None
