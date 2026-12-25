import math
import random
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import rand_score
import Interpretable_model
from scipy.stats import ttest_ind


def center_select(X, k):
    n_samples, n_features = X.shape
    centers = np.zeros((k, n_features))
    first_idx = np.random.randint(n_samples)
    centers[0] = X[first_idx]
    for i in range(1, k):
        distances = np.zeros(n_samples)
        for j in range(n_samples):
            min_dist = np.inf
            for c in range(i):
                dist = np.sum((X[j] - centers[c]) ** 2)
                min_dist = min(min_dist, dist)
            distances[j] = min_dist
        probabilities = distances / distances.sum()
        cumulative_prob = np.cumsum(probabilities)
        r = np.random.rand()
        next_idx = np.searchsorted(cumulative_prob, r)
        centers[i] = X[next_idx]
    return centers


def write_distance_map(data):
    with open('dis_map.txt', 'w') as file:
        for line in data:
            for each in line:
                file.write(str(each))
                file.write(" ")
            file.write("\n")


def read_data(filename):
    file = open(filename, "r")
    lines = file.readlines()
    label_list = list()
    time_series_set = list()
    for line in lines:
        result = line.split("\t")
        label_list.append(int(result[0]))
        time_series = list()
        i = 1
        while i < len(result):
            time_series.append(float(result[i]))
            i = i + 1
        time_series_set.append(time_series)
    return label_list, np.array(time_series_set)


def z_normalize(series: np.ndarray) -> np.ndarray:
    if len(series) == 0:
        return series
    mean_val = np.mean(series)
    std_val = np.std(series)
    if std_val == 0:
        return np.zeros_like(series)
    return (series - mean_val) / std_val


def extract_subsequence(time_series: np.ndarray, start_idx: int, length: int) -> np.ndarray:
    return time_series[start_idx:start_idx + length]


def compute_sdist(subsequence: np.ndarray, time_series: np.ndarray) -> float:
    sub_len = len(subsequence)
    ts_len = len(time_series)
    if sub_len > ts_len:
        return float('inf')
    min_dist = float('inf')
    normalized_sub = z_normalize(subsequence)
    for i in range(ts_len - sub_len + 1):
        window = time_series[i:i + sub_len]
        normalized_window = z_normalize(window)
        dist = np.sqrt(np.sum((normalized_sub - normalized_window) ** 2)) / len(normalized_sub)
        if dist < min_dist:
            min_dist = dist
    return min_dist


def compute_distance_vector(subsequence: np.ndarray, dataset: np.ndarray) -> np.ndarray:
    distances = []
    for ts in dataset:
        dist = compute_sdist(subsequence, ts)
        distances.append(dist)
    return np.array(distances)


def compute_gap(distance_vector: np.ndarray, k: int) -> tuple[float, float, dict[str, any]]:
    sorted_indices = np.argsort(distance_vector)
    sorted_distances = distance_vector[sorted_indices]
    max_gap = -float('inf')
    best_split_idx = -1
    best_split_point = 0
    n = len(sorted_distances)
    for i in range(1, n):
        left_distances = sorted_distances[:i]
        right_distances = sorted_distances[i:]
        ratio = len(left_distances) / len(right_distances)
        if 1 / k < ratio < (1 - 1 / k):
        # if 1/4 < ratio < 3/4:
            mu_a = np.mean(left_distances)
            mu_b = np.mean(right_distances)
            sigma_a = np.std(left_distances)
            sigma_b = np.std(right_distances)
            gap = mu_b - sigma_b - (mu_a + sigma_a)
            if gap > max_gap:
                max_gap = gap
                best_split_idx = i
                best_split_point = (sorted_distances[i - 1] + sorted_distances[i]) / 2
    info = {
        'split_idx': best_split_idx
    }
    return max_gap, best_split_point, info


def build_distance_map(dataset: np.ndarray, u_shapelets: list[dict]):
    n_series = len(dataset)
    n_shapelets = len(u_shapelets)
    distance_map = np.zeros((n_series, n_shapelets))
    for i, shapelet in enumerate(u_shapelets):
        distance_map[:, i] = shapelet['dist_vector']
    return distance_map


def choose_best_index(dataset: np.ndarray, u_shapelets: list[dict], k: int):
    index = 0
    label_history = list()
    rand_score_list = list()
    first_labels = [0] * len(dataset)
    label_history.append(first_labels)
    while index < len(u_shapelets):
        u_shapelets_temp = u_shapelets[0: index + 1]
        distance_map = build_distance_map(dataset, u_shapelets_temp)
        kmeans_model = KMeans(n_clusters=k)
        kmeans_model.fit(distance_map)
        kmeans_labels = kmeans_model.labels_
        last_labels = label_history[len(label_history) - 1]
        rand = rand_score(last_labels, kmeans_labels)
        cri = 1 - rand
        rand_score_list.append(cri)
        label_history.append(kmeans_labels)
        index = index + 1
    min_index = np.argmin(rand_score_list)
    best_index_u_shapelets = u_shapelets[0: min_index + 1]
    return best_index_u_shapelets


class U_shapelets_Extractor:
    def __init__(self, r: int = 100, min_len: float = 0.09, max_len: float = 0.11,
                 local_search_radius: int = 1, k_best: int = 10):
        self.r = r
        self.min_len_ratio = min_len
        self.max_len_ratio = max_len
        self.local_search_radius = local_search_radius
        self.k_best = k_best
        self.u_shapelets = []

    def random_sample_candidates(self, dataset: np.ndarray, r: int, k: int) -> list[dict]:
        candidates = []
        n_series = len(dataset)
        min_length = min(len(T) for T in dataset)
        min_len = max(3, int(self.min_len_ratio * min_length))
        max_len = min(min_length, int(self.max_len_ratio * min_length))
        # max_len = min(min_length, int(min_length * 0.3))
        # min_len = max(3, int(min_length * 0.3))
        times = math.ceil(r / (max_len - min_len + 1))
        for sl in range(min_len, max_len + 1):
            print(sl)
            for _ in range(times):
                ts_idx = random.randint(0, n_series - 1)
                ts = dataset[ts_idx]
                n = len(ts)
                start_pos = random.randint(0, n - sl)
                subsequence = extract_subsequence(ts, start_pos, sl)
                dist_vector = compute_distance_vector(subsequence, dataset)
                gap, split_point, info = compute_gap(dist_vector, k)
                candidate = {
                    'subsequence': subsequence.copy(),
                    'ts_idx': ts_idx,
                    'start_idx': start_pos,
                    'length': sl,
                    'gap': gap,
                    'split_point': split_point,
                    'dist_vector': dist_vector,
                    'info': info
                }
                candidates.append(candidate)
        return candidates

    def create_neighborhood(self, dataset: np.ndarray, candidate: dict, k: int) -> list[dict]:
        neighborhood = []
        n = len(dataset[candidate['ts_idx']])
        for pos in range(max(0, candidate['start_idx'] - self.local_search_radius), min(n - candidate['length'] + 1, candidate['start_idx'] + self.local_search_radius + 1)):
            for length in range(max(3, candidate['length'] - self.local_search_radius), min(n - pos + 1, candidate['length'] + self.local_search_radius + 1)):
                if pos == candidate['start_idx'] and length == candidate['length']:
                    continue
                if (pos - candidate['start_idx'])**2 + (length - candidate['length'])**2 <= self.local_search_radius**2:
                    subsequence = extract_subsequence(dataset[candidate['ts_idx']], pos, length)
                    dist_vector = compute_distance_vector(subsequence, dataset)
                    gap, split_point, info = compute_gap(dist_vector, k)
                    neighbor = {
                        'subsequence': subsequence.copy(),
                        'ts_idx': candidate['ts_idx'],
                        'start_idx': pos,
                        'length': length,
                        'gap': gap,
                        'split_point': split_point,
                        'dist_vector': dist_vector,
                        'info': info
                    }
                    neighborhood.append(neighbor)
        print(len(neighborhood))
        return neighborhood

    def local_search(self, candidate: dict, dataset: np.ndarray, k: int) -> dict:
        current_candidate = candidate.copy()
        neighborhood = self.create_neighborhood(dataset, current_candidate, k)
        for neighbor in neighborhood:
            if neighbor['gap'] > candidate['gap']:
                current_candidate = neighbor
        return current_candidate

    def extract_u_shapelets(self, dataset: np.ndarray, k: int) -> list[dict]:
        print(f"开始提取u-shapelets...")
        candidates = self.random_sample_candidates(dataset, self.r, k)
        candidates.sort(key=lambda x: x['gap'], reverse=True)
        top_k_candidates = candidates[:self.k_best]
        print(f"选择top-{self.k_best}个候选进行局部搜索...")
        optimized_shapelets = []
        for i, candidate in enumerate(top_k_candidates):
            print(f"  处理候选 {i + 1}/{self.k_best}, 初始gap: {candidate['gap']:.4f}")
            optimized = self.local_search(candidate, dataset, k)
            optimized_shapelets.append(optimized)
            print(optimized['length'])
            print(f"    优化后gap: {optimized['gap']:.4f}")
        optimized_shapelets.sort(key=lambda x: x['gap'], reverse=True)
        optimized_shapelets = optimized_shapelets[0:10]
        print(f"u-shapelet提取完成")
        self.u_shapelets = optimized_shapelets
        return optimized_shapelets

    def clustering(self, distance_map, true_labels, k):
        N, M = distance_map.shape
        prev_labels = np.zeros(N)
        cri_history = []
        rand_history = []
        best_cri = float('inf')
        best_labels = None
        best_num_shapelets = 0
        best_centers = np.zeros(k)
        for num_shapelets in range(1, min(M, 10) + 1):
            current_map = distance_map[:, :num_shapelets]
            kmeans = KMeans(n_clusters=k)
            kmeans.fit(current_map)
            current_labels = kmeans.labels_
            current_centers = kmeans.cluster_centers_
            if num_shapelets == 1:
                cri = 1.0
            else:
                rand_index = rand_score(prev_labels, current_labels)
                cri = 1 - rand_index
            cri_history.append(cri)
            if true_labels is not None:
                rand_true = rand_score(true_labels, current_labels)
                rand_history.append(rand_true)
            if cri < best_cri:
                best_cri = cri
                best_labels = current_labels.copy()
                best_num_shapelets = num_shapelets
                best_centers = current_centers
            pre_labels = current_labels.copy()
        return best_labels, best_num_shapelets, cri_history, rand_history, best_centers


def write_u_shapelets(u_shapelets: list[dict], dataset):
    for each_u_shapelet in u_shapelets:
        ts_id = each_u_shapelet['ts_idx']
        print(each_u_shapelet)
        print(dataset[ts_id])


file_name = "Trace.tsv"
label, ts_set = read_data(file_name)
USE = U_shapelets_Extractor()
k = 4
# i = 0
# rand_sum = 0
# while i < 10:
u_shapelets_set = USE.extract_u_shapelets(ts_set, k)
write_u_shapelets(u_shapelets_set, ts_set)
# u_shapelets_set = choose_best_index(ts_set, u_shapelets_set, k)
dis_map = build_distance_map(ts_set, u_shapelets_set)
write_distance_map(dis_map)
# pred_labels, best_num, cri_history, rand_history, pred_centroids = USE.clustering(dis_map, np.array(label), k)
# current_map = dis_map[:, :best_num]
# rand1 = rand_history[best_num - 1]
kmeans_centers = center_select(dis_map, k)
kmeans = KMeans(n_clusters=k, init=kmeans_centers)
kmeans.fit(dis_map)
pred_labels = kmeans.labels_
pred_centroids = kmeans.cluster_centers_
rand1 = rand_score(pred_labels, label)
print(pred_labels)
depth = math.ceil(math.log2(k)) + 1
interpretable_model = Interpretable_model.InterpretableClustering(n_clusters=k, tree_max_depth=depth)
interpretable_model = interpretable_model.fit(dis_map, pred_labels, pred_centroids, np.array(label))
interpretable_model.visualize_tree_structure()
new_label = interpretable_model.assignments
rand2 = rand_score(label, new_label)
print(rand1)
print(rand2)
# rand_sum = rand_sum + rand2
# i = i + 1
# print(rand_sum / 10)




