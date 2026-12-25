from itertools import combinations
import numpy as np


def gini_impurity(y: np.ndarray):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    proportions = counts / len(y)
    gini = 1.0 - np.sum(proportions ** 2)
    return gini


class BivariateCARTTree:
    def __init__(self, max_depth: int, min_samples_split: int = 2, min_samples_leaf: int = 1, H: int = 12):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None
        self.n_features = None
        self.H = H

    def generate_directions(self):
        np.random.seed(42)
        angles = np.linspace(0, np.pi, self.H, endpoint=False)
        directions = np.array([np.cos(angles), np.sin(angles)]).T
        return directions

    def find_best_split_univariate(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        best_gain = -np.inf
        best_split = None
        for feature_id in range(n_features):
            feature_values = X[:, feature_id]
            sorted_indices = np.argsort(feature_values)
            sorted_values = feature_values[sorted_indices]
            sorted_y = y[sorted_indices]
            unique_values = np.unique(sorted_values)
            if len(unique_values) <= 1:
                continue
            thresholds = (unique_values[:-1] + unique_values[1:]) / 2
            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                    continue
                n_left, n_right = np.sum(left_mask), np.sum(right_mask)
                gini_left = gini_impurity(y[left_mask])
                gini_right = gini_impurity(y[right_mask])
                gini_gain = gini_impurity(y) - ((n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right)
                if gini_gain > best_gain:
                    best_gain = gini_gain
                    best_split = {
                        'feature_id': feature_id,
                        'threshold': threshold,
                        'gain': gini_gain,
                        'n_left': n_left,
                        'n_right': n_right,
                        'type': 'univariate'
                    }
        return best_split

    def find_best_split_bivariate(self, X: np.ndarray, y: np.ndarray, directions: np.ndarray):
        n_samples, n_features = X.shape
        best_gain = -np.inf
        best_split = None
        feature_pairs = list(combinations(range(n_features), 2))
        for feat_i, feat_j in feature_pairs:
            X_pair = X[:, [feat_i, feat_j]]
            for direction in directions:
                projections = np.dot(X_pair, direction)
                sorted_indices = np.argsort(projections)
                sorted_projections = projections[sorted_indices]
                sorted_y = y[sorted_indices]
                unique_projections = np.unique(sorted_projections)
                if len(unique_projections) <= 1:
                    continue
                thresholds = (unique_projections[:-1] + unique_projections[1:]) / 2
                for threshold in thresholds:
                    left_mask = projections <= threshold
                    right_mask = ~left_mask
                    if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                        continue
                    n_left, n_right = np.sum(left_mask), np.sum(right_mask)
                    gini_left = gini_impurity(y[left_mask])
                    gini_right = gini_impurity(y[right_mask])
                    gini_gain = gini_impurity(y) - ((n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right)
                    if gini_gain > best_gain:
                        best_gain = gini_gain
                        w = np.zeros(n_features)
                        w[feat_i] = direction[0]
                        w[feat_j] = direction[1]
                        best_split = {
                            'w': w,
                            'b': -threshold,
                            'gain': gini_gain,
                            'n_left': n_left,
                            'n_right': n_right,
                            'feature_pair': (feat_i, feat_j),
                            'direction': direction,
                            'type': 'bivariate'
                        }
        return best_split

    def find_best_split(self, X: np.ndarray, y: np.ndarray):
        directions = self.generate_directions()
        best_univariate = self.find_best_split_univariate(X, y)
        best_bivariate = self.find_best_split_bivariate(X, y, directions)
        best_split = None
        if best_univariate is None and best_bivariate is None:
            return None
        elif best_univariate is None:
            best_split = best_bivariate
        elif best_bivariate is None:
            best_split = best_univariate
        else:
            best_split = best_univariate if best_univariate['gain'] >= best_bivariate['gain'] else best_bivariate
        return best_split

    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0):
        n_samples = len(X)
        # 创建叶节点情况1:满足不分裂条件
        if depth >= self.max_depth or n_samples < self.min_samples_split or len(np.unique(y)) == 1:
            unique, counts = np.unique(y, return_counts=True)
            majority_label = unique[np.argmax(counts)]
            return {
                'type': 'leaf',
                'label': majority_label,
                'n_samples': n_samples,
                'depth': depth,
                'class_distribution': dict(zip(unique, counts))
            }
        # 创建叶节点情况2:找不到合适分割条件
        best_split = self.find_best_split(X, y)
        if best_split is None or best_split['gain'] <= 0:
            unique, counts = np.unique(y, return_counts=True)
            majority_label = unique[np.argmax(counts)]
            return {
                'type': 'leaf',
                'label': majority_label,
                'n_samples': n_samples,
                'depth': depth,
                'class_distribution': dict(zip(unique, counts))
            }
        # 创建决策节点
        if best_split['type'] == 'univariate':
            feature_id = best_split['feature_id']
            threshold = best_split['threshold']
            left_mask = X[:, feature_id] <= threshold
            right_mask = ~left_mask
        else:
            w = best_split['w']
            b = best_split['b']
            projections = np.dot(X, w) + b
            left_mask = projections <= 0
            right_mask = ~left_mask
        if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
            unique, counts = np.unique(y, return_counts=True)
            majority_label = unique[np.argmax(counts)]
            return {
                'type': 'leaf',
                'label': majority_label,
                'n_samples': n_samples,
                'depth': depth,
                'class_distribution': dict(zip(unique, counts))
            }
        left_subtree = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        right_subtree = self.build_tree(X[right_mask], y[right_mask], depth + 1)
        node = {
            'type': 'decision',
            'split_info': best_split,
            'left': left_subtree,
            'right': right_subtree,
            'n_samples': n_samples,
            'depth': depth
        }
        return node

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.n_features = X.shape[1]
        self.tree = self.build_tree(X, y)
        return self

    def predict_single(self, x: np.ndarray, node: dict):
        if node['type'] == 'leaf':
            return node['label']
        split_info = node['split_info']
        if split_info['type'] == 'univariate':
            feature_id = split_info['feature_id']
            threshold = split_info['threshold']
            if x[feature_id] <= threshold:
                return self.predict_single(x, node['left'])
            else:
                return self.predict_single(x, node['right'])
        else:
            w = split_info['w']
            b = split_info['b']
            projection = np.dot(x, w) + b
            if projection <= 0:
                return self.predict_single(x, node['left'])
            else:
                return self.predict_single(x, node['right'])

    def predict(self, X: np.ndarray):
        if self.tree is None:
            raise ValueError("模型未训练，请先调用fit方法")
        predictions = np.array([self.predict_single(x, self.tree) for x in X])
        return predictions

    def get_tree_info(self):
        if self.tree is None:
            raise ValueError("树模型未训练")
        info = {
            'n_nodes': 0,
            'n_leaves': 0,
            'max_depth': 0,
            'node_types': {'univariate': 0, 'bivariate': 0, 'leaf': 0},
            'feature_used': set()
        }

        def traverse(node):
            if node['type'] == 'leaf':
                info['n_leaves'] += 1
                info['n_nodes'] += 1
                info['node_types']['leaf'] += 1
                info['max_depth'] = max(info['max_depth'], node['depth'])
            else:
                info['n_nodes'] += 1
                split_type = node['split_info']['type']
                info['node_types'][split_type] += 1
                info['max_depth'] = max(info['max_depth'], node['depth'])
                if split_type == 'univariate':
                    feature_id = node['split_info']['feature_id']
                    info['feature_used'].add(feature_id)
                else:
                    w = node['split_info']['w']
                    nonzero_indices = np.where(np.abs(w) > 1e-6)[0]
                    info['feature_used'].update(nonzero_indices)
                traverse(node['left'])
                traverse(node['right'])

        traverse(self.tree)
        info['n_feature_used'] = len(info['feature_used'])
        return info

    def visualize_tree(self, max_depth: int, feature_names: list[str] = None):
        if self.tree is None:
            print("模型未训练")
            return
        if feature_names is None:
            feature_names = [f"特征{i}" for i in range(self.n_features)]

        def print_node(node, prefix="", is_left=True):
            if node['type'] == 'leaf':
                label = node['label']
                n_samples = node['n_samples']
                class_dist = node.get('class_distribution', {})
                dist_str = ", ".join([f"{k}:{v}" for k, v in class_dist.items()])
                print(f"{prefix}{'├── ' if not is_left else '└── '}叶节点: 聚类{label} (样本数: {n_samples}, 分布: {{{dist_str}}})")
            else:
                split_info = node['split_info']
                if split_info['type'] == 'univariate':
                    feature_name = feature_names[split_info['feature_id']]
                    threshold = split_info['threshold']
                    print(f"{prefix}{'├── ' if not is_left else '└── '}决策节点: {feature_name} ≤ {threshold:.3f} (增益: {split_info['gain']:.3f})")
                else:
                    feat_i, feat_j = split_info['feature_pair']
                    feature_names_pair = f"{feature_names[feat_i]}, {feature_names[feat_j]}"
                    print(f"{prefix}{'├── ' if not is_left else '└── '}决策节点: 双变量分割 [{feature_names_pair}] (增益: {split_info['gain']:.3f})")
                if node['depth'] < max_depth:
                    new_prefix = prefix + ("│   " if not is_left else "    ")
                    print_node(node['left'], new_prefix, True)
                    print_node(node['right'], new_prefix, False)
        print("决策树结构:")
        print("=" * 60)
        print_node(self.tree)
        print("=" * 60)
        tree_info = self.get_tree_info()
        print(f"\n树信息:")
        print(f"  总节点数: {tree_info['n_nodes']}")
        print(f"  叶节点数: {tree_info['n_leaves']}")
        print(f"  最大深度: {tree_info['max_depth']}")
        print(f"  使用特征数: {tree_info['n_feature_used']}/{self.n_features}")
        print(f"  节点类型: 单变量={tree_info['node_types'].get('univariate', 0)}, "
              f"双变量={tree_info['node_types'].get('bivariate', 0)}")

