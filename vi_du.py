"""Ví dụ nhỏ chung cho bốn mô hình. Giá minh họa tính theo nghìn INR."""

import numpy as np

import decision_tree as dt
import knn
from config import LABELS

X = np.array([[2.0], [4.0], [8.0], [10.0]])
q = np.array([[5.5]])
prices = np.array([10.0, 12.0, 24.0, 26.0])
labels = np.array([0, 0, 1, 2])


def minh_hoa_knn():
    ref = (X - X.min()) / (X.max() - X.min())
    z = (q - X.min()) / (X.max() - X.min())
    print("1. K = 3 • RAM sau chuẩn hóa", ref.ravel(), "• Mẫu mới", z.item())
    D = knn.distances(z, ref, "Euclidean")
    print("2. Khoảng cách", D[0])
    ids = knn.nearest(D, 3)
    print("3. RAM gần nhất", X[ids[0], 0])
    cls = knn.phan_loai(ids, labels)[0]
    value = knn.hoi_quy(ids, prices)[0]
    print("4A. Phiếu", labels[ids[0]], "→", LABELS[cls])
    print("4B. Trung bình", prices[ids[0]], "→", round(value, 3), "nghìn INR")
    assert cls == 0 and np.isclose(value, 46 / 3)


def minh_hoa_cay():
    counts = np.bincount(labels)
    print("Phân loại • 1. Entropy", dt.entropy(counts), "• Gini", dt.gini(counts))
    table = dt.bang_gain(X, prices, labels, ["RAM"])
    print("2. Lợi ích từng ngưỡng")
    print(table[["nguong", "info_gain", "gini_gain"]].round(5).to_string(index=False))
    tree = dt.fit_tree(X, labels, "rating_class", 1, 1)
    print("3. Chọn RAM ≤", tree["threshold"], "• Gini Gain", tree["gain"])
    cls = dt.predict(tree, q)[0]
    print("4. RAM 5,5 đi trái →", LABELS[cls])
    print("Hồi quy • 1. Giá trung bình", dt.trung_binh(prices))
    print("2. MSE gốc", dt.mse(prices))
    print("3 và 4. MSE sau chia và mức giảm")
    print(table[["nguong", "mse_sau", "giam_mse"]].round(5).to_string(index=False))
    reg = dt.fit_tree(X, prices, "price", 1, 1)
    value = dt.predict(reg, q)[0]
    print("RAM ≤", reg["threshold"], "→", value, "nghìn INR")
    assert cls == 0 and value == 11 and tree["gain"] == 0.375 and reg["gain"] == 49


if __name__ == "__main__":
    minh_hoa_knn()
    minh_hoa_cay()
