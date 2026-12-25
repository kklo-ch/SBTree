import numpy as np
from sklearn.metrics import rand_score

import Oblique_tree


class InterpretableClustering:
    def __init__(self, n_clusters: int, tree_max_depth: int, mu_init: float = 1.0, max_iter: int = 10):
        self.n_clusters = n_clusters
        self.tree_max_depth = tree_max_depth
        self.mu_init = mu_init
        self.max_iter = max_iter
        self.centroids = None
        self.tree_model = None
        self.assignments = None
        self.history = []

    def compute_kmeans_cost(self, X: np.ndarray, assignments: np.ndarray, centroids: np.ndarray):
        cost = 0.0
        for k in range(self.n_clusters):
            cluster_points = X[assignments == k]
            if len(cluster_points) > 0:
                distances = np.sum((cluster_points - centroids[k])**2, axis=1)
                cost += np.sum(distances)
        return cost

    def cluster_step(self, X: np.ndarray, tree_predictions: np.ndarray, current_centroids: np.ndarray, mu: float):
        n_samples, n_features = X.shape
        assignments = np.zeros(n_samples, dtype=int)
        assignment_costs = np.zeros(n_samples)
        for n in range(n_samples):
            distances = np.zeros(self.n_clusters)
            for k in range(self.n_clusters):
                d = np.sum((X[n] - current_centroids[k])**2)
                penalty = mu * (1 if k != tree_predictions[n] else 0)
                distances[k] = d + penalty
            assignments[n] = np.argmin(distances)
        new_centroids = np.zeros_like(current_centroids)
        for k in range(self.n_clusters):
            cluster_points = X[assignments == k]
            if len(cluster_points) > 0:
                new_centroids[k] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[k] = current_centroids[k]
        clustering_cost = self.compute_kmeans_cost(X, assignments, current_centroids)
        return assignments, new_centroids, clustering_cost

    def tree_step(self, X: np.ndarray, assignments: np.ndarray):
        tree_model = Oblique_tree.BivariateCARTTree(max_depth=self.tree_max_depth, H=30)
        tree_model.fit(X, assignments)
        return tree_model

    def fit(self, X: np.ndarray, initial_assignments: np.ndarray, initial_centroids: np.ndarray, y_true: np.ndarray):
        n_samples, n_features = X.shape
        rand_list = list()
        print("步骤1: 开始可解释性聚类训练...")
        print(f"  样本数: {n_samples}, 特征数: {n_features}, 聚类数: {self.n_clusters}")
        free_clustering_cost = self.compute_kmeans_cost(X, initial_assignments, initial_centroids)
        print(f"  自由聚类成本: {free_clustering_cost:.2f}")
        print(f"  自由聚类分布: {np.bincount(initial_assignments)}")
        print("\n步骤2: 初始化双变量CART树...")
        tree_model = self.tree_step(X, initial_assignments)
        tree_predictions = tree_model.predict(X)
        initial_disagreement = np.sum(initial_assignments != tree_predictions)
        rand_scores = rand_score(tree_predictions, y_true)
        print(rand_scores)
        rand_list.append(rand_scores)
        tree_info = tree_model.get_tree_info()
        tree_model.visualize_tree(tree_info['max_depth'])
        print(f"  初始树结构: {tree_info['n_nodes']}节点, {tree_info['n_leaves']}叶节点")
        print(f"  初始树深度: {tree_info['max_depth']}, 使用特征数: {tree_info['n_feature_used']}")
        print(f"  初始不一致性: {initial_disagreement}/{n_samples} ({initial_disagreement / n_samples * 100:.1f}%)")
        print(f"\n步骤3: 开始联合优化 (最大迭代次数: {self.max_iter})...")
        assignments = initial_assignments.copy()
        centroids = initial_centroids.copy()
        mu = self.mu_init
        for iteration in range(self.max_iter):
            assignments, centroids, clustering_cost = self.cluster_step(X, tree_predictions, centroids, mu)
            tree_model = self.tree_step(X, assignments)
            tree_predictions = tree_model.predict(X)
            disagreement = np.sum(assignments != tree_predictions)
            total_cost = clustering_cost + mu * disagreement
            rand = rand_score(y_true, assignments)
            print(rand)
            tree_info1 = tree_model.get_tree_info()
            tree_model.visualize_tree(tree_info1['max_depth'])
            if rand < rand_list[len(rand_list) - 1]:
                break
            else:
                rand_list.append(rand)
            self.history.append({
                'iteration': iteration,
                'clustering_cost': clustering_cost,
                'disagreement': disagreement,
                'mu': mu,
                'total_cost': total_cost
            })
            print(
                f"  迭代 {iteration:3d}: "
                f"聚类成本={clustering_cost:8.2f}, "
                f"不一致={disagreement:5d}, "
                f"μ={mu:6.2f}, "
                f"总成本={total_cost:8.2f}, "
            )
            if iteration > 0 and np.abs(self.history[-2]['total_cost'] - total_cost) < 1e-4:
                print(f"  收敛于迭代 {iteration}")
                break
            mu *= 1.1
            if disagreement == 0:
                print(f"  分配与树预测完全一致，提前停止于迭代 {iteration}")
                break
        self.centroids = centroids
        self.tree_model = tree_model
        self.assignments = assignments
        print(f"\n优化完成，总迭代次数: {len(self.history)}")
        tree_info = tree_model.get_tree_info()
        print(f"\n最终树结构:")
        print(f"  决策节点数: {tree_info['n_nodes'] - tree_info['n_leaves']}")
        print(f"  叶节点数: {tree_info['n_leaves']}")
        print(f"  树深度: {tree_info['max_depth']}")
        print(f"  使用的特征数: {tree_info['n_feature_used']}/{n_features}")
        print(f"  节点类型分布: 单变量={tree_info['node_types'].get('univariate', 0)}, "
              f"双变量={tree_info['node_types'].get('bivariate', 0)}")
        return self

    def predict(self, X: np.ndarray):
        if self.tree_model is None:
            raise ValueError("模型未训练，请先调用fit方法")
        return self.tree_model.predict(X)

    def visualize_tree_structure(self, feature_names : list[str] = None):
        if self.tree_model is None:
            print("树模型未训练")
            return
        self.tree_model.visualize_tree(self.tree_max_depth, feature_names)
