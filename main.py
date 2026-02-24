"""
=============================================================
  K-Nearest Neighbors (KNN) - Thuật toán từ đầu (from scratch)
  Ứng dụng trên Wine Dataset
=============================================================
"""

import warnings
warnings.filterwarnings("ignore")

from utils import load_and_prepare_data
from train import find_best_k, train_and_evaluate, plot_results


def print_eda(X, y, feature_names, class_names):
    """Thực hiện EDA cơ bản"""
    import numpy as np
    import pandas as pd
    
    print("\n" + "="*60)
    print("   EDA - EXPLORATORY DATA ANA    LYSIS")
    print("="*60)
    print(f"\n✓ Shape:")
    print(f"   Số mẫu: {X.shape[0]}")
    print(f"   Số đặc trưng: {X.shape[1]}")
    
    print(f"\n✓ Class Distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"   {class_names[cls]}: {count} mẫu ({100*count/len(y):.1f}%)")
    
    print(f"\n✓ Feature Description (min, max, mean, std):")
    for i, fname in enumerate(feature_names):
        col = X[:, i]
        print(f"   {fname:30s}: min={col.min():8.2f}, max={col.max():8.2f}, mean={col.mean():7.2f}, std={col.std():6.2f}")
    
    print(f"\n✓ 5 mẫu đầu tiên:")
    df = pd.DataFrame(X[:5], columns=feature_names)
    df['Class'] = [class_names[c] for c in y[:5]]
    print(df.to_string(index=False))


def main():
    print("=" * 60)
    print("  KNN - WINE DATASET (từ file wine-dataset/wine.data)")
    print("=" * 60)
    
    # ══════════════════════════════════════════════════════════
    # 1. TẢI DỮ LIỆU
    # ══════════════════════════════════════════════════════════
    print("\n Đang tải dữ liệu từ thư mục wine-dataset...")
    X_train_scaled, X_test_scaled, y_train, y_test, scaler_scaled, feature_names, class_names, X_orig, y_orig = load_and_prepare_data(use_scaling=True)
    
    # Load dữ liệu gốc (không scale)
    X_train_orig, X_test_orig, _, _, _, _, _, _, _ = load_and_prepare_data(use_scaling=False)
    
    print(f"✓ Dữ liệu đã tải thành công!")
    
    # ══════════════════════════════════════════════════════════
    # 2. EDA CƠ BẢN
    # ══════════════════════════════════════════════════════════
    print_eda(X_orig, y_orig, feature_names, class_names)
    
    print(f"\n  Train/Test Split:")
    print(f"   Train: {X_train_orig.shape[0]} mẫu")
    print(f"   Test:  {X_test_orig.shape[0]} mẫu")
    print(f"   Ratio: 80/20")
    
    # ══════════════════════════════════════════════════════════
    # 3. KNN VỚI ĐẶC TRƯNG GỐC (KHÔNG SCALE)
    # ══════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("   TEST 1: KNN với đặc trưng GỐC (KHÔNG chuẩn hóa)")
    print("="*60)
    
    from algorithms import KNNClassifier
    
    k_values = [1, 3, 5, 7, 9]
    print(f"\nThử k = {k_values}:")
    
    results_orig = {}
    for k in k_values:
        knn = KNNClassifier(k=k)
        knn.fit(X_train_orig, y_train)
        acc_train = knn.score(X_train_orig, y_train)
        acc_test = knn.score(X_test_orig, y_test)
        results_orig[k] = (acc_train, acc_test)
        print(f"   k={k}: Train Accuracy = {acc_train:.4f} | Test Accuracy = {acc_test:.4f}")
    
    best_k_orig = max(results_orig, key=lambda k: results_orig[k][1])
    print(f"\n→ K tốt nhất: k = {best_k_orig} (Test Accuracy = {results_orig[best_k_orig][1]:.4f})")
    
    # ══════════════════════════════════════════════════════════
    # 4. KNN VỚI ĐẶC TRƯNG CHUẨN HÓA (SCALE)
    # ══════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("   TEST 2: KNN với đặc trưng CHUẨN HÓA (scaled)")
    print("="*60)
    
    print(f"\nThử k = {k_values}:")
    
    results_scaled = {}
    for k in k_values:
        knn = KNNClassifier(k=k)
        knn.fit(X_train_scaled, y_train)
        acc_train = knn.score(X_train_scaled, y_train)
        acc_test = knn.score(X_test_scaled, y_test)
        results_scaled[k] = (acc_train, acc_test)
        print(f"   k={k}: Train Accuracy = {acc_train:.4f} | Test Accuracy = {acc_test:.4f}")
    
    best_k_scaled = max(results_scaled, key=lambda k: results_scaled[k][1])
    print(f"\n→ K tốt nhất: k = {best_k_scaled} (Test Accuracy = {results_scaled[best_k_scaled][1]:.4f})")
    
    # ══════════════════════════════════════════════════════════
    # 5. SO SÁNH
    # ══════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("   SO SÁNH KẾT QUẢ")
    print("="*60)
    
    best_acc_orig = results_orig[best_k_orig][1]
    best_acc_scaled = results_scaled[best_k_scaled][1]
    
    print(f"\nKNN với đặc trưng gốc       (k={best_k_orig}): Test Accuracy = {best_acc_orig:.4f}")
    print(f"KNN với đặc trưng chuẩn hóa (k={best_k_scaled}): Test Accuracy = {best_acc_scaled:.4f}")
    print(f"\nHiệu suất: {best_acc_scaled - best_acc_orig:+.4f} (chuẩn hóa {'tốt hơn' if best_acc_scaled > best_acc_orig else 'kém hơn'})")
    
    print("\n" + "=" * 60)
    print("   HOÀN THÀNH!")
    print("=" * 60)


if __name__ == "__main__":
    main()

