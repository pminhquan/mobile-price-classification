"""Mục 3.3. Bốn máy giả định, giá tính bằng nghìn INR."""
import numpy as np
import pandas as pd
import knn
import decision_tree as dt
from config import LABELS, OUT

NAMES = ["RAM", "Pin", "Bo nho", "CPU"]
X = np.array([[2, 4000, 64, 2.4],
              [4, 5500, 128, 2.0],
              [8, 4500, 512, 2.8],
              [10, 6000, 256, 3.2]])
q = np.array([[5.5, 5000, 128, 2.6]])
prices = np.array([10., 12., 24., 26.])
labels = np.array([0, 0, 1, 2])


def minh_hoa_knn():
    # Bước 1. Chuẩn hóa riêng từng cột theo 4 máy Train.
    low = X.min(axis=0)
    span = X.max(axis=0) - low
    ref, z = (X-low)/span, (q-low)/span
    table = pd.DataFrame(ref, columns=NAMES, index=['M1','M2','M3','M4'])
    print("1. Min–Max", table.round(6), "Mẫu mới", z.round(6), sep="\n")
    for metric, order, price in [('Euclidean', [1,0,3], 16), ('Manhattan', [1,0,2], 46/3)]:
        D = knn.distances(z, ref, metric)
        table[metric] = D[0]
        print("2.", metric, D[0].round(6))
        ids = knn.nearest(D, 3)
        print("3. K = 3", ['M'+str(i+1) for i in ids[0]])
        cls = knn.phan_loai(ids, labels)[0]
        val = knn.hoi_quy(ids, prices)[0]
        print("4. Phiếu", labels[ids[0]], "→", LABELS[cls])
        print("   Giá", prices[ids[0]], "→", round(val,6), "nghìn INR")
        assert ids[0].tolist() == order and cls == 0 and np.isclose(val, price)
    table.to_csv(OUT / 'vi_du_knn.csv', index_label='Mau')


def minh_hoa_cay():
    # Bước 1–2. Cây dùng giá trị gốc và xét 3 trung điểm trên mỗi cột.
    counts = np.bincount(labels)
    print("1. Entropy", dt.entropy(counts), "Gini", dt.gini(counts), "MSE", dt.mse(prices))
    table = dt.bang_gain(X, prices, labels, NAMES)
    print("2. Xét 12 ngưỡng", table.round(6).to_string(index=False), sep="\n")
    table.to_csv(OUT / 'vi_du_cay.csv', index=False)
    for task, y, gain, value in [('rating_class', labels, 'gini_gain', 0), ('price', prices, 'giam_mse', 11)]:
        # Bước 3. Ba ngưỡng đồng hạng. fit_tree giữ cột đầu tiên.
        tied = table.loc[np.isclose(table[gain], table[gain].max()), ['thuoc_tinh','nguong']]
        print("3.", gain, "đồng hạng", tied.to_dict('records'))
        tree = dt.fit_tree(X, y, task, depth=1, leaf=1)
        pred = dt.predict(tree, q)[0]
        assert tree['feature'] == 0 and tree['threshold'] == 6 and pred == value
        print("4. RAM 5,5 ≤ 6 → trái →", LABELS[pred] if task == 'rating_class' else f'{pred:g} nghìn INR')


if __name__ == '__main__':
    minh_hoa_knn()
    minh_hoa_cay()
