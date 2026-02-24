"""
Unit tests cho KNN classifier và các hàm liên quan
"""

import unittest
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from algorithms import KNNClassifier
from utils import load_and_prepare_data, print_data_info
from train import find_best_k, train_and_evaluate


class TestKNNClassifier(unittest.TestCase):
    """Test class KNNClassifier"""
    
    def setUp(self):
        """Chuẩn bị dữ liệu cho test"""
        # Tạo dữ liệu giả đơn giản
        np.random.seed(42)
        self.X_train = np.random.randn(20, 2)
        self.y_train = np.array([0] * 10 + [1] * 10)
        self.X_test = np.random.randn(5, 2)
        self.y_test = np.array([0, 0, 1, 1, 0])
    
    def test_knn_initialization(self):
        """Test khởi tạo KNN"""
        knn = KNNClassifier(k=3, distance="euclidean")
        self.assertEqual(knn.k, 3)
        self.assertEqual(knn.distance, "euclidean")
    
    def test_knn_fit(self):
        """Test fit method"""
        knn = KNNClassifier(k=3)
        knn.fit(self.X_train, self.y_train)
        self.assertTrue(np.array_equal(knn.X_train, self.X_train))
        self.assertTrue(np.array_equal(knn.y_train, self.y_train))
    
    def test_knn_predict_shape(self):
        """Test predict trả về shape chính xác"""
        knn = KNNClassifier(k=3)
        knn.fit(self.X_train, self.y_train)
        predictions = knn.predict(self.X_test)
        self.assertEqual(predictions.shape, (5,))
    
    def test_knn_score(self):
        """Test score method"""
        knn = KNNClassifier(k=3)
        knn.fit(self.X_train, self.y_train)
        score = knn.score(self.X_test, self.y_test)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
    
    def test_distance_euclidean(self):
        """Test khoảng cách Euclidean"""
        knn = KNNClassifier(k=3, distance="euclidean")
        a = np.array([0, 0])
        b = np.array([3, 4])
        dist = knn._dist(a, b)
        self.assertAlmostEqual(dist, 5.0, places=5)
    
    def test_distance_manhattan(self):
        """Test khoảng cách Manhattan"""
        knn = KNNClassifier(k=3, distance="manhattan")
        a = np.array([0, 0])
        b = np.array([3, 4])
        dist = knn._dist(a, b)
        self.assertEqual(dist, 7.0)
    
    def test_invalid_distance(self):
        """Test distance không hợp lệ"""
        knn = KNNClassifier(k=3, distance="invalid")
        with self.assertRaises(ValueError):
            knn._dist(np.array([0, 0]), np.array([1, 1]))


class TestDataLoading(unittest.TestCase):
    """Test hàm load và xử lý dữ liệu"""
    
    def test_load_and_prepare_data(self):
        """Test load_and_prepare_data"""
        X_train, X_test, y_train, y_test, scaler, feature_names, class_names = load_and_prepare_data()
        
        # Kiểm tra shape
        self.assertEqual(X_train.ndim, 2)
        self.assertEqual(X_test.ndim, 2)
        self.assertEqual(X_train.shape[1], X_test.shape[1])  # Cùng số đặc trưng
        
        # Kiểm tra kích thước
        self.assertGreater(X_train.shape[0], X_test.shape[0])
        
        # Kiểm tra tên
        self.assertEqual(len(feature_names), X_train.shape[1])
        self.assertEqual(len(class_names), 3)  # 3 loại rượu
    
    def test_train_test_split_ratio(self):
        """Test tỷ lệ chia train/test"""
        X_train, X_test, y_train, y_test, _, _, _ = load_and_prepare_data(test_size=0.2)
        total = X_train.shape[0] + X_test.shape[0]
        test_ratio = X_test.shape[0] / total
        self.assertAlmostEqual(test_ratio, 0.2, places=1)


class TestTrainingFunctions(unittest.TestCase):
    """Test hàm huấn luyện"""
    
    def setUp(self):
        """Chuẩn bị dữ liệu cho test"""
        self.X_train, self.X_test, self.y_train, self.y_test, _, self.feature_names, self.class_names = load_and_prepare_data()
    
    def test_find_best_k(self):
        """Test find_best_k function"""
        best_k, k_range, train_acc, test_acc = find_best_k(
            KNNClassifier, self.X_train, self.X_test, 
            self.y_train, self.y_test, k_range=range(1, 6)
        )
        
        # Kiểm tra best_k là số nguyên trong range
        self.assertIsInstance(best_k, (int, np.integer))
        self.assertGreaterEqual(best_k, 1)
        self.assertLessEqual(best_k, 5)
        
        # Kiểm tra accuracy
        self.assertEqual(len(train_acc), 5)
        self.assertEqual(len(test_acc), 5)
        
        for acc in train_acc + test_acc:
            self.assertGreaterEqual(acc, 0.0)
            self.assertLessEqual(acc, 1.0)
    
    def test_train_and_evaluate(self):
        """Test train_and_evaluate function"""
        knn_best, y_pred = train_and_evaluate(
            best_k=5, 
            X_train=self.X_train, 
            X_test=self.X_test,
            y_train=self.y_train, 
            y_test=self.y_test, 
            class_names=self.class_names
        )
        
        # Kiểm tra predictions
        self.assertEqual(y_pred.shape, (self.X_test.shape[0],))
        self.assertTrue(all(pred in [0, 1, 2] for pred in y_pred))


class TestIntegration(unittest.TestCase):
    """Test integration toàn bộ quy trình"""
    
    def test_full_pipeline(self):
        """Test toàn bộ quy trình từ load data đến predict"""
        # Load dữ liệu
        X_train, X_test, y_train, y_test, _, _, _ = load_and_prepare_data()
        
        # Tìm k tốt nhất
        best_k, _, _, _ = find_best_k(
            KNNClassifier, X_train, X_test, 
            y_train, y_test, k_range=range(1, 6)
        )
        
        # Huấn luyện
        knn = KNNClassifier(k=best_k)
        knn.fit(X_train, y_train)
        
        # Dự đoán
        y_pred = knn.predict(X_test)
        
        # Kiểm tra kết quả
        accuracy = np.mean(y_pred == y_test)
        self.assertGreaterEqual(accuracy, 0.5)  # Ít nhất tốt hơn random guess (1/3)


if __name__ == "__main__":
    # Chạy tests
    unittest.main(verbosity=2)
