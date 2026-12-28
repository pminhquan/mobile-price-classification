from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

FILE = 'mobile_price_classification.csv'

SEED = 42

FEATURES = ['ram_gb',
 'storage_gb',
 'battery_mah',
 'screen_inches',
 'main_camera_mp',
 'front_camera_mp',
 'refresh_rate_hz',
 'cpu_ghz',
 'supports_5g',
 'charging_w',
 'release_year']

FIELDS = ['RAM (GB)',
 'Bộ nhớ trong (GB)',
 'Pin (mAh)',
 'Màn hình (inch)',
 'Camera chính (MP)',
 'Camera trước (MP)',
 'Tần số quét (Hz)',
 'CPU (GHz)',
 'Hỗ trợ 5G',
 'Sạc (W)',
 'Năm ra mắt']

LABELS = ['Giá rẻ', 'Tầm trung', 'Cận cao cấp', 'Cao cấp']

BANDS = ['Dưới 4 triệu', '4 đến dưới 8 triệu', '8 đến dưới 15 triệu', 'Từ 15 triệu']

MODELS = ['GNB', 'KNN', 'Decision Tree']

C = 4

METRIC = 'Manhattan'

K = 15

TREE_PARAMS = ('gini', 8, 5)

PRIORITY = 2

PRESETS = {'Minh họa bỏ phiếu 2–1': [12.0, 512.0, 5850.0, 6.98, 48.0, 12.0, 120.0, 3.37, 0.0, 45.0, 2025.0],
 'RAM 4 GB · Bộ nhớ 128 GB · CPU 1.91 GHz': [4.0,
                                             128.0,
                                             4400.0,
                                             6.0,
                                             13.0,
                                             5.0,
                                             90.0,
                                             1.91,
                                             0.0,
                                             5.0,
                                             2024.0],
 'RAM 4 GB · Bộ nhớ 256 GB · CPU 1.76 GHz': [4.0,
                                             256.0,
                                             3600.0,
                                             6.62,
                                             64.0,
                                             32.0,
                                             60.0,
                                             1.76,
                                             0.0,
                                             45.0,
                                             2023.0],
 'RAM 6 GB · Bộ nhớ 256 GB · CPU 2.04 GHz': [6.0,
                                             256.0,
                                             4200.0,
                                             6.19,
                                             48.0,
                                             32.0,
                                             90.0,
                                             2.04,
                                             1.0,
                                             80.0,
                                             2022.0],
 'RAM 16 GB · Bộ nhớ 512 GB · CPU 3.62 GHz': [16.0,
                                              512.0,
                                              4750.0,
                                              6.83,
                                              108.0,
                                              50.0,
                                              165.0,
                                              3.62,
                                              0.0,
                                              67.0,
                                              2016.0],
 'Minh họa ba phiếu khác nhau': [8.0,
                                 256.0,
                                 5500.0,
                                 5.87,
                                 48.0,
                                 12.0,
                                 90.0,
                                 2.88,
                                 1.0,
                                 25.0,
                                 2026.0]}

MINS = [2.0, 32.0, 2300.0, 4.96, 8.0, 5.0, 60.0, 1.0, 0.0, 5.0, 2016.0]

MAXS = [16.0, 1024.0, 7000.0, 7.48, 200.0, 50.0, 165.0, 4.03, 1.0, 120.0, 2026.0]

REPORT = [{'Mô hình': 'GNB',
  'Accuracy Val': 0.80417,
  'Đúng trên Test': 191,
  'Accuracy Test': 0.79583,
  'Precision': 0.79728,
  'Recall': 0.79546,
  'F1-macro': 0.7954},
 {'Mô hình': 'KNN',
  'Accuracy Val': 0.78542,
  'Đúng trên Test': 188,
  'Accuracy Test': 0.78333,
  'Precision': 0.78782,
  'Recall': 0.78206,
  'F1-macro': 0.78345},
 {'Mô hình': 'Decision Tree',
  'Accuracy Val': 0.80833,
  'Đúng trên Test': 187,
  'Accuracy Test': 0.77917,
  'Precision': 0.77808,
  'Recall': 0.7812,
  'F1-macro': 0.77762},
 {'Mô hình': 'Majority Voting',
  'Accuracy Val': 0.81667,
  'Đúng trên Test': 192,
  'Accuracy Test': 0.8,
  'Precision': 0.8025,
  'Recall': 0.79992,
  'F1-macro': 0.80009}]

SIZES = [1680, 480, 240]

CM = [[57, 5, 0, 0], [6, 44, 6, 0], [0, 11, 46, 7], [0, 2, 11, 45]]

def label_price(price):
    return np.searchsorted([4_000_000, 8_000_000, 15_000_000], price, side="right")

def clean_data(df):
    d = df[FEATURES + ["price_vnd", "price_range"]].apply(pd.to_numeric, errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.loc[d.price_vnd.gt(0)].drop_duplicates().reset_index(drop=True)
    if not np.array_equal(label_price(d.price_vnd), d.price_range):
        raise ValueError("Nhãn price_range không khớp với giá và các mốc 4, 8, 15 triệu.")
    for col in FEATURES:
        if col == "supports_5g":
            valid = d[col].isin([0, 1])
        elif col == "release_year":
            valid = d[col].between(2016, 2026) & (d[col] % 1 == 0)
        else:
            valid = d[col].gt(0)
        d.loc[~valid, col] = np.nan
    return d.dropna(subset=FEATURES, how="all").reset_index(drop=True)

def split_ids(y):
    train, rest = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=1/3, stratify=y[rest], random_state=SEED)
    return train, val, test

def train_fill(X):
    fill = X.median()
    fill["supports_5g"] = X["supports_5g"].mode().iloc[0]
    if fill.isna().any():
        raise ValueError("Tập Train có cột hoàn toàn trống.")
    return fill

def to_array(X, fill):
    return X[FEATURES].fillna(fill).to_numpy(dtype=float)

def minmax(X, lower, upper):
    span = upper - lower
    return np.divide(X - lower, span, out=np.zeros_like(X, dtype=float), where=span > 0)

def prior(y):
    return np.bincount(y, minlength=C) / len(y)

def fit_gnb(X, y):
    mu = np.array([X[y == c].mean(axis=0) for c in range(C)])
    var = np.array([((X[y == c] - mu[c]) ** 2).mean(axis=0) for c in range(C)])
    return prior(y), mu, np.maximum(var, 1e-9)

def score_gnb(X, model):
    p, mu, var = model
    delta = X[:, None, :] - mu[None, :, :]
    log_pdf = -0.5 * (np.log(2 * np.pi * var) + delta**2 / var)
    return np.log(p) + log_pdf.sum(axis=2)

def proba_gnb(scores):
    a = np.exp(scores - scores.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)

def distances(X, reference, metric):
    if metric not in ("Euclidean", "Manhattan"):
        raise ValueError("Khoảng cách không hợp lệ.")
    D = np.empty((len(X), len(reference)))
    for i, x in enumerate(X):
        delta = reference - x
        if metric == "Euclidean":
            D[i] = np.sqrt(np.sum(delta ** 2, axis=1))
        else:
            D[i] = np.abs(delta).sum(axis=1)
    return D

def nearest(D, k):
    return np.argsort(D, axis=1, kind="stable")[:, :k]

def predict_knn(neighbors, y_ref):
    preds = []
    for row in neighbors:
        labels = y_ref[row]
        counts = np.bincount(labels, minlength=C)
        tied = np.flatnonzero(counts == counts.max())
        preds.append(next(c for c in labels if c in tied))
    return np.array(preds)

def impurity(counts, criterion):
    counts = np.asarray(counts, dtype=float)
    p = counts / counts.sum(axis=-1, keepdims=True)
    if criterion == "entropy":
        return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)
    if criterion == "gini":
        return 1 - (p**2).sum(axis=-1)
    raise ValueError("Cần chọn entropy hoặc gini.")

def best_threshold(column, y, criterion, min_leaf):
    order = np.argsort(column, kind="stable")
    x = column[order]
    n = len(x)
    cuts = np.flatnonzero(x[:-1] < x[1:]) + 1
    cuts = cuts[(cuts >= min_leaf) & (n - cuts >= min_leaf)]
    if len(cuts) == 0:
        return 0.0, None

    # Mỗi hàng lưu số mẫu của từng lớp từ đầu tới vị trí đang xét.
    prefix = np.cumsum(np.eye(C, dtype=int)[y[order]], axis=0)
    left = prefix[cuts - 1]
    right = prefix[-1] - left
    gain = (impurity(prefix[-1], criterion)
            - cuts / n * impurity(left, criterion)
            - (n - cuts) / n * impurity(right, criterion))
    j = np.argmax(gain)
    cut = cuts[j]
    return float(gain[j]), float((x[cut - 1] + x[cut]) / 2)

def fit_tree(X, y, criterion, max_depth, min_leaf, depth=0):
    counts = np.bincount(y, minlength=C)
    node = {"label": int(counts.argmax()), "n": len(y)}
    if np.count_nonzero(counts) == 1 or depth >= max_depth or len(y) < 2 * min_leaf:
        return node

    options = [best_threshold(col, y, criterion, min_leaf) for col in X.T]
    j = max(range(X.shape[1]), key=lambda f: options[f][0])
    gain, t = options[j]
    if t is None or gain <= 1e-12:
        return node

    left = X[:, j] <= t
    node.update(feature=j, threshold=t, gain=gain)
    node["left"] = fit_tree(X[left], y[left], criterion, max_depth, min_leaf, depth + 1)
    node["right"] = fit_tree(X[~left], y[~left], criterion, max_depth, min_leaf, depth + 1)
    return node

def tree_path(tree, x):
    path = []
    node = tree
    while "feature" in node:
        j, t = node["feature"], node["threshold"]
        go_left = x[j] <= t
        path.append([FIELDS[j], x[j], "≤" if go_left else ">", t, node["n"]])
        node = node["left"] if go_left else node["right"]
    return node["label"], path, node["n"]

def majority_voting(votes, priority):
    counts = np.stack([(votes == c).sum(axis=1) for c in range(C)], axis=1)
    pred = counts.argmax(axis=1)
    tie = counts.max(axis=1) == 1
    pred[tie] = votes[tie, priority]
    return pred, counts, tie

def load_models(csv_path, file_version):
    data = clean_data(pd.read_csv(csv_path))
    y = data["price_range"].to_numpy(dtype=int)
    train, _, _ = split_ids(y)
    frame = data.iloc[train][FEATURES]
    A = to_array(frame, train_fill(frame))
    lo, hi = A.min(axis=0), A.max(axis=0)
    target = y[train]
    return {"gnb": fit_gnb(A, target), "tree": fit_tree(A, target, *TREE_PARAMS),
            "ref": minmax(A, lo, hi), "y": target, "ids": train+1, "lo": lo, "hi": hi}

def infer(values, models):
    X = np.array(values, dtype=float).reshape(1, -1)
    Z = minmax(X, models["lo"], models["hi"])
    prob = proba_gnb(score_gnb(X, models["gnb"]))[0]
    D = distances(Z, models["ref"], METRIC)
    ids = nearest(D, K)
    knn_label = predict_knn(ids, models["y"])[0]
    tree_label, steps, n = tree_path(models["tree"], X[0])
    votes = np.array([[prob.argmax(), knn_label, tree_label]])
    labels, counts, tie = majority_voting(votes, PRIORITY)
    close = ids[0]
    neighbors = pd.DataFrame({"STT trong CSV": models["ids"][close], METRIC: D[0, close].round(5),
                              "Phân khúc": [LABELS[c] for c in models["y"][close]]})
    return labels[0], counts.max(), tie[0], votes[0], prob, neighbors, steps, n

def phone_inputs():
    profile = st.selectbox("Cấu hình mẫu", list(PRESETS))
    default = PRESETS[profile]
    values = [None] * len(FEATURES)
    with st.form("thong_so", border=False):
        columns = st.columns(2)
        for pos, j in enumerate([0, 1, 2, 9, 3, 6, 4, 5, 7, 10, 8]):
            with columns[pos % 2]:
                key = profile + FEATURES[j]
                if j == 8:
                    values[j] = st.selectbox(FIELDS[j], [0, 1], index=int(default[j]),
                                             format_func=lambda v: "Có" if v else "Không", key=key)
                else:
                    number = float if j in (3, 7) else int
                    values[j] = st.number_input(FIELDS[j], min_value=number(MINS[j]),
                                                max_value=number(MAXS[j]), value=number(default[j]),
                                                step=0.01 if number is float else 1, key=key)
        st.form_submit_button("Phân loại mức giá", type="primary", use_container_width=True)
    return values

def show_prediction(values, models):
    label, count, tie, votes, prob, neighbors, steps, n = infer(values, models)
    tally = f"{count}/3 phiếu" if not tie else "Ba phiếu khác nhau"
    st.markdown(f"""
    <div style="background:linear-gradient(115deg,#103856,#05695F);color:white;
         border-radius:18px;padding:23px 26px;margin:0 0 10px">
      <div style="color:#C7F7EA;font-size:13px;letter-spacing:1px">MAJORITY VOTING · {tally}</div>
      <div style="font-size:34px;font-weight:750;line-height:1.35;margin:9px 0 0">{LABELS[label]}</div>
      <div style="font-size:18px;color:#EEFAF6">{BANDS[label]} đồng</div>
    </div>""", unsafe_allow_html=True)
    if tie:
        st.info(f"Hòa phiếu. Chọn {MODELS[PRIORITY]} theo kết quả Validation.")
    for name, choice in zip(["Gaussian Naive Bayes", "KNN", "Decision Tree"], votes):
        left, right = st.columns([1.45, 1])
        left.write(name)
        right.markdown(f"**{LABELS[choice]}**")
    st.caption("Số phiếu thể hiện mức đồng thuận giữa ba mô hình.")
    with st.expander("GNB · Xác suất theo mô hình"):
        st.dataframe(pd.DataFrame({"Phân khúc": LABELS, "Xác suất (%)": (100*prob).round(3)}),
                     hide_index=True)
    with st.expander(f"KNN · {K} láng giềng gần nhất"):
        st.dataframe(neighbors, hide_index=True)
    with st.expander("Decision Tree · Đường đi đến lá"):
        st.dataframe(pd.DataFrame(steps, columns=["Thuộc tính", "Giá trị", "So sánh", "Ngưỡng", "Mẫu"]),
                     hide_index=True)
        st.caption(f"Lá cuối có {n} mẫu Train.")

def main():
    st.set_page_config(page_title="Phân loại mức giá điện thoại", page_icon="📱", layout="wide")
    st.markdown("""<style>
    .block-container {max-width:1120px;padding-top:3.7rem;padding-bottom:2rem}
    div[data-testid="stFormSubmitButton"] button {background:#08776D;border-color:#08776D;
      color:white;font-weight:650;min-height:2.9rem;border-radius:12px}
    </style>""", unsafe_allow_html=True)
    st.title("Phân loại mức giá điện thoại")
    st.caption("11 thông số  ·  3 mô hình  ·  4 phân khúc  |  Dữ liệu mô phỏng, chỉ dùng cho học tập.")
    csv = Path(__file__).resolve().with_name(FILE)
    if not csv.is_file():
        st.error(f"Đặt {FILE} cùng thư mục với ứng dụng rồi tải lại trang.")
        st.stop()
    try:
        models = cached_load(str(csv), csv.stat().st_mtime_ns)
    except (KeyError, ValueError, OSError) as exc:
        st.error(f"Không đọc được dữ liệu. Kiểm tra lại CSV. {exc}")
        st.stop()
    demo, results = st.tabs(["Dự đoán", "Đánh giá mô hình"])
    with demo:
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.subheader("Thông số điện thoại")
            values = phone_inputs()
        with right:
            st.subheader("Kết quả phân loại")
            show_prediction(values, models)
            st.caption("Chỉnh thông số rồi bấm Phân loại mức giá để cập nhật kết quả.")
    with results:
        st.subheader("Kết quả trên dữ liệu mô phỏng")
        for col, title, num in zip(st.columns(3), ["Train", "Validation", "Test"], SIZES):
            col.metric(title, num)
        table = pd.DataFrame(REPORT).set_index("Mô hình")
        st.dataframe(table)
        st.caption("Chỉ số tính theo tỷ lệ từ 0 đến 1. Precision, Recall và F1 dùng trung bình macro.")
        st.markdown(f"**KNN** dùng {METRIC} với K = {K}. "
                    f"**Decision Tree** dùng {TREE_PARAMS[0]}, độ sâu tối đa {TREE_PARAMS[1]} "
                    f"và tối thiểu {TREE_PARAMS[2]} mẫu mỗi lá.")
        st.markdown("**Ma trận nhầm lẫn của Majority Voting**")
        st.dataframe(pd.DataFrame(CM, columns=LABELS, index=LABELS))
        st.caption("Hàng là nhãn thật, cột là nhãn dự đoán. Các bảng lấy từ lần chạy notebook đã xuất ứng dụng.")

cached_load = st.cache_resource(show_spinner="Đang chuẩn bị 3 mô hình…")(load_models)
if __name__ == "__main__":
    main()
