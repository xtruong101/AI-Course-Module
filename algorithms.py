"""
K-Nearest Neighbors (KNN) - Thuật toán từ đầu (from scratch)
"""

import numpy as np
from collections import Counter


class KNNClassifier:
    """
    K-Nearest Neighbors Classifier tự cài đặt.

    Thuật toán:
      1. Lưu toàn bộ tập huấn luyện.
      2. Với mỗi điểm test, tính khoảng cách Euclidean tới
         tất cả điểm train.
      3. Chọn k điểm gần nhất.
      4. Dự đoán nhãn theo đa số phiếu (majority vote).
    """

    def __init__(self, k: int = 5, distance: str = "euclidean"):
        self.k = k
        self.distance = distance

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        """Tính khoảng cách giữa hai điểm."""
        if self.distance == "euclidean":
            return np.sqrt(np.sum((a - b) ** 2))
        elif self.distance == "manhattan":
            return np.sum(np.abs(a - b))
        else:
            raise ValueError(f"Unknown distance: {self.distance}")

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Huấn luyện (lưu tập huấn luyện)."""
        self.X_train = X
        self.y_train = y
        return self

    def _predict_one(self, x: np.ndarray) -> int:
        """Dự đoán cho một điểm."""
        dists = np.array([self._dist(x, xtr) for xtr in self.X_train])
        k_idx = np.argsort(dists)[: self.k]
        k_labels = self.y_train[k_idx]
        return Counter(k_labels).most_common(1)[0][0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán cho tập dữ liệu."""
        return np.array([self._predict_one(x) for x in X])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Tính độ chính xác."""
        return np.mean(self.predict(X) == y)
