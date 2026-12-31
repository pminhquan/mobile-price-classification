import numpy as np

from config import C


# %% Phân loại • Bước 1. Tính Entropy và Gini tại nút.
def entropy(count):
    p = count / count.sum(axis=-1, keepdims=True)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def gini(count):
    p = count / count.sum(axis=-1, keepdims=True)
    return 1 - (p**2).sum(axis=-1)


# %% Phân loại • Bước 2. Tính Information Gain hoặc Gini Gain.
def gain_phan_loai(parent, left, right, criterion):
    n = parent.sum()
    w_left = left.sum(axis=-1)
    w_right = right.sum(axis=-1)
    return (
        criterion(parent) - (w_left * criterion(left) + w_right * criterion(right)) / n
    )


# %% Hồi quy • Bước 1. Tính giá trung bình.
def trung_binh(y):
    return y.mean()


# %% Hồi quy • Bước 2. MSE của nút cha.
def mse(y):
    return np.mean((y - trung_binh(y)) ** 2)


# %% Hồi quy • Bước 3. MSE có trọng số sau khi chia.
def mse_sau_chia(left, right):
    return (len(left) * mse(left) + len(right) * mse(right)) / (len(left) + len(right))


# %% Hồi quy • Bước 4. Mức giảm MSE theo định nghĩa và dạng rút gọn.
def giam_mse(y, left, right):
    return mse(y) - mse_sau_chia(left, right)


def giam_mse_nhanh(k, n, left_mean, right_mean):
    return k * (n - k) / n**2 * (left_mean - right_mean) ** 2


# %% Dùng chung • Thử mọi trung điểm hợp lệ của từng thuộc tính.


def best_threshold(col, y, task, leaf):
    order = col.argsort(kind="stable")
    x, a = col[order], y[order]
    n = len(a)
    k = np.flatnonzero(x[1:] > x[:-1]) + 1
    k = k[(k >= leaf) & (n - k >= leaf)]
    if not k.size:
        return None
    if task == "price":
        sums = a.astype(float).cumsum()
        left = sums[k - 1] / k
        right = (sums[-1] - sums[k - 1]) / (n - k)
        gain = giam_mse_nhanh(k, n, left, right)  # Mức giảm MSE
    else:
        counts = np.eye(C)[a].cumsum(axis=0)
        left = counts[k - 1]
        right = counts[-1] - left
        gain = gain_phan_loai(counts[-1], left, right, gini)
    i = gain.argmax()
    cut = k[i]
    return float(gain[i]), float((x[cut - 1] + x[cut]) / 2)


# %% Phân loại bước 3 và hồi quy sau bước 4 • Chọn phép chia tốt nhất và dừng theo độ sâu, cỡ lá, độ thuần.
def fit_tree(X, y, task, depth, leaf):
    value = trung_binh(y) if task == "price" else np.bincount(y).argmax()
    node = dict(value=value, n=len(y))
    if depth == 0 or len(y) < 2 * leaf or np.ptp(y) == 0:
        return node
    best = 1e-12
    for j in np.flatnonzero(np.ptp(X, axis=0)):
        option = best_threshold(X[:, j], y, task, leaf)
        if option and option[0] > best:
            best, threshold = option
            node.update(feature=j, threshold=threshold, gain=best)
    if "feature" in node:
        left = X[:, node["feature"]] <= node["threshold"]
        for key, mask in [("left", left), ("right", ~left)]:
            node[key] = fit_tree(X[mask], y[mask], task, depth - 1, leaf)
    return node


# %% Phân loại bước 4 và dự đoán giá • Đi theo điều kiện đến lá.
def predict(tree, X):
    result = []
    for row in X:
        node = tree
        while "feature" in node:
            go_left = row[node["feature"]] <= node["threshold"]
            node = node["left" if go_left else "right"]
        result.append(node["value"])
    return np.array(result)


# %% Bảng tính theo buổi 12. Mỗi dòng ứng với một ngưỡng của một thuộc tính.
def bang_gain(X, prices, labels, names):
    import pandas as pd

    parent = np.bincount(labels, minlength=C)
    rows = []
    for j, name in enumerate(names):
        values = np.unique(X[:, j])
        for t in (values[:-1] + values[1:]) / 2:
            mask = X[:, j] <= t
            left = np.bincount(labels[mask], minlength=C)
            right = parent - left
            a, b = prices[mask], prices[~mask]
            gain = giam_mse(prices, a, b)
            assert np.isclose(
                gain, giam_mse_nhanh(len(a), len(prices), a.mean(), b.mean())
            )
            rows.append(
                [
                    name,
                    t,
                    len(a),
                    len(b),
                    gain_phan_loai(parent, left, right, entropy),
                    gain_phan_loai(parent, left, right, gini),
                    mse_sau_chia(a, b),
                    gain,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "thuoc_tinh",
            "nguong",
            "trai",
            "phai",
            "info_gain",
            "gini_gain",
            "mse_sau",
            "giam_mse",
        ],
    )


if __name__ == "__main__":
    from vi_du import minh_hoa_cay

    minh_hoa_cay()
