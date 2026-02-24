"""
Huấn luyện và đánh giá mô hình KNN trên Wine Dataset
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from algorithms import KNNClassifier
from utils import load_and_prepare_data, print_data_info


def find_best_k(knn_class, X_train, X_test, y_train, y_test, k_range=None):
    """
    Tìm k tối ưu bằng cách thử nhiều giá trị k.
    
    Args:
        - knn_class: KNN classifier class
        - X_train, X_test, y_train, y_test: Training and testing data
        - k_range: List/range of k values to try. Default: range(1, 21)
    
    Returns:
        - best_k: Giá trị k tốt nhất
        - k_range: Dãy k đã thử
        - train_acc: Độ chính xác train
        - test_acc: Độ chính xác test
    """
    if k_range is None:
        k_range = range(1, 21)
    
    print(f"\n 🔍 Tìm k tối ưu (k = {list(k_range)})...")
    train_acc, test_acc = [], []
    
    for k in k_range:
        knn = knn_class(k=k)
        knn.fit(X_train, y_train)
        train_acc.append(knn.score(X_train, y_train))
        test_acc.append(knn.score(X_test, y_test))
    
    best_k = list(k_range)[np.argmax(test_acc)]
    best_acc = max(test_acc)
    print(f"   → k tốt nhất: k = {best_k}  (Accuracy test = {best_acc:.4f})")
    
    return best_k, k_range, train_acc, test_acc


def plot_results(knn_best, X_train, X_test, y_train, y_test, y_pred, 
                 best_k, k_range, train_acc, test_acc, 
                 feature_names, class_names, output_path="knn_wine_results.png"):
    """
    Vẽ các biểu đồ phân tích kết quả.
    """
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("KNN Classifier – Wine Dataset", fontsize=16, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)
    
    # ── (A) Accuracy vs k ─────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(k_range, train_acc, "o-", label="Train", color="#2196F3")
    ax1.plot(k_range, test_acc,  "s-", label="Test",  color="#F44336")
    ax1.axvline(best_k, linestyle="--", color="gray", label=f"Best k={best_k}")
    ax1.set_xlabel("Giá trị k")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("(A) Accuracy theo k")
    ax1.legend(); ax1.grid(alpha=0.3)
    
    # ── (B) Confusion Matrix ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    cm = confusion_matrix(y_test, y_pred)
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(3)); ax2.set_yticks(range(3))
    ax2.set_xticklabels(class_names, rotation=15)
    ax2.set_yticklabels(class_names)
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    ax2.set_title(f"(B) Confusion Matrix  (k={best_k})")
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black",
                     fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax2)
    
    # ── (C) Decision boundary (2 đặc trưng đầu) ─────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    f1, f2 = 0, 9   # alcohol & color_intensity
    X2_train = X_train[:, [f1, f2]]
    X2_test  = X_test[:,  [f1, f2]]
    
    knn2 = KNNClassifier(k=best_k)
    knn2.fit(X2_train, y_train)
    
    x_min, x_max = X2_train[:, 0].min()-1, X2_train[:, 0].max()+1
    y_min, y_max = X2_train[:, 1].min()-1, X2_train[:, 1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 120),
                         np.linspace(y_min, y_max, 120))
    Z = knn2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    
    colors_bg = ["#BBDEFB", "#C8E6C9", "#FFCDD2"]
    colors_pt = ["#1565C0", "#2E7D32", "#C62828"]
    cmap_bg = plt.cm.colors.ListedColormap(colors_bg)
    
    ax3.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_bg)
    for cls in range(3):
        mask = y_train == cls
        ax3.scatter(X2_train[mask, 0], X2_train[mask, 1],
                    c=colors_pt[cls], s=20, label=class_names[cls], edgecolors="k", linewidths=0.3)
    ax3.set_xlabel(feature_names[f1])
    ax3.set_ylabel(feature_names[f2])
    ax3.set_title(f"(C) Decision Boundary  (k={best_k})")
    ax3.legend(fontsize=8); ax3.grid(alpha=0.2)
    
    # ── (D) Feature importance (dựa vào variance) ────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    importance = np.var(X_train, axis=0)
    idx = np.argsort(importance)[::-1]
    ax4.barh(range(len(feature_names)),
             importance[idx][::-1],
             color="#7E57C2", edgecolor="white")
    ax4.set_yticks(range(len(feature_names)))
    ax4.set_yticklabels([feature_names[i] for i in idx[::-1]], fontsize=8)
    ax4.set_xlabel("Variance (sau chuẩn hóa)")
    ax4.set_title("(D) Variance của các đặc trưng")
    ax4.grid(axis="x", alpha=0.3)
    
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n Biểu đồ đã lưu: {output_path}")
    plt.close()


def train_and_evaluate(best_k, X_train, X_test, y_train, y_test, class_names):
    """
    Huấn luyện mô hình với k tốt nhất và in kết quả.
    """
    knn_best = KNNClassifier(k=best_k)
    knn_best.fit(X_train, y_train)
    y_pred = knn_best.predict(X_test)
    
    print(f"\n Kết quả với k = {best_k}:")
    print(f"   Train Accuracy : {knn_best.score(X_train, y_train):.4f}")
    print(f"   Test  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    
    print(f"\n Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    return knn_best, y_pred
