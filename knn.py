"""Buổi 11 • KNN lưu dữ liệu Train. Mỗi lần dự đoán mới tính khoảng cách."""

import numpy as np

from config import C

# %% Bước 1 • Chọn K thử nghiệm và nạp dữ liệu đã chuẩn hóa.
K_VALUES = [1, 3, 5, 7, 11, 15, 23]


def fit_knn(X, y):
    return X, y


# %% Bước 2 • Euclidean = căn tổng bình phương, Manhattan = tổng trị tuyệt đối.
def distances(X, reference, metric):
    if metric not in ("Euclidean", "Manhattan"):
        raise ValueError("Khoảng cách không hợp lệ")
    D = np.empty((len(X), len(reference)))
    for i, x in enumerate(X):
        delta = reference - x
        if metric == "Euclidean":
            D[i] = np.sqrt(np.sum(delta**2, axis=1))
        else:
            D[i] = np.abs(delta).sum(axis=1)
    return D


# %% Bước 3 • Sắp tăng dần và lấy K chỉ số đầu.
def nearest(D, k):
    if not 1 <= k <= D.shape[1]:
        raise ValueError("K phải từ 1 đến số mẫu Train")
    return np.argsort(D, axis=1, kind="stable")[:, :k]


# %% Bước 4A • Đếm phiếu. Hòa thì ưu tiên lớp hòa gần nhất.
def phan_loai(ids, y):
    preds = []
    for row in ids:
        labels = y[row]
        counts = np.bincount(labels, minlength=C)
        tied = np.flatnonzero(counts == counts.max())
        preds.append(next(c for c in labels if c in tied))
    return np.array(preds)


# %% Bước 4B • Trung bình cộng giá của K láng giềng.
def hoi_quy(ids, y):
    return y[ids].mean(axis=1)


def predict(X, ref, y, task, k, metric):
    D = distances(X, ref, metric)
    ids = nearest(D, k)
    if task == "price":
        return hoi_quy(ids, y)
    return phan_loai(ids, y)


# %% Bước 5 • So sánh K trên Validation trong validation.py. Ví dụ tính tay dưới đây.
if __name__ == "__main__":
    from vi_du import minh_hoa_knn

    minh_hoa_knn()
