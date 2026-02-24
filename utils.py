"""
Hàm tiện ích cho xử lý dữ liệu Wine
"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_wine_from_file(filepath=None):
    """
    Tải dữ liệu Wine từ file CSV.
    Format: class, feature1, feature2, ..., feature13
    """
    if filepath is None:
        # Tìm file từ thư mục hiện tại hoặc từ đường dẫn tuyệt đối
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(current_dir, "wine-dataset", "wine.data")
    
    # Tên các đặc trưng
    feature_names = (
        'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash', 'Magnesium',
        'Total phenols', 'Flavanoids', 'Nonflavanoid phenols', 'Proanthocyanins',
        'Color intensity', 'Hue', 'OD280/OD315 of diluted wines', 'Proline'
    )
    
    # Tải dữ liệu từ file
    df = pd.read_csv(filepath, header=None, sep=',')
    
    # Cột đầu tiên là class label (1, 2, 3) → chuyển thành (0, 1, 2)
    y = df.iloc[:, 0].values - 1
    X = df.iloc[:, 1:].values
    
    class_names = np.array(['class_0', 'class_1', 'class_2'])
    
    return X, y, feature_names, class_names


def load_and_prepare_data(test_size=0.2, random_state=42, use_scaling=True):
    """
    Tải dữ liệu Wine từ file và chia train/test.
    
    Args:
        - test_size: tỉ lệ test set
        - random_state: seed cho reproducibility
        - use_scaling: có chuẩn hóa dữ liệu hay không
    
    Returns:
        - X_train, X_test, y_train, y_test: Dữ liệu đã chia
        - scaler: StandardScaler fit trên train data (None nếu không scale)
        - feature_names: Tên các đặc trưng
        - class_names: Tên các lớp
        - X_orig, y_orig: Dữ liệu gốc chưa chia
    """
    # Tải dữ liệu từ file
    X_orig, y_orig, feature_names, class_names = load_wine_from_file()
    
    # Chia train/test (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_orig, y_orig, test_size=test_size, random_state=random_state, stratify=y_orig
    )
    
    # Chuẩn hóa dữ liệu (nếu cần)
    scaler = None
    if use_scaling:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler, feature_names, class_names, X_orig, y_orig


def print_data_info(X, y, feature_names, class_names):
    """In thông tin về dữ liệu."""
    df = pd.DataFrame(X, columns=feature_names)
    df["class"] = y
    
    print(f"\n Thông tin tập dữ liệu:")
    print(f"   Số mẫu     : {X.shape[0]}")
    print(f"   Số đặc trưng: {X.shape[1]}")
    print(f"   Số lớp     : {len(np.unique(y))} ({list(class_names)})")
    print(f"\nPhân phối lớp:\n{df['class'].value_counts().rename(index={i: class_names[i] for i in range(3)})}")
    print(f"\n5 dòng đầu:\n{df.head()}")
