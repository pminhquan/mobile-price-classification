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

CATALOG = ('samsung|Galaxy A06|5000 6.7 50 8 60 2 0 25 2024|4/64/3190 6/128/3790\n'
 'g|Redmi 14C|5160 6.88 50 13 120 2 0 18 2024|4/128/3290\n'
 'r|Redmi 15C|6000 6.9 50 8 120 2 0 33 2025|4/128/3690 6/128/3990\n'
 'f|Redmi Note 14 4G|5500 6.67 108 20 120 2.2 0 33 2025|6/128/4990 8/128/5490 8/256/6290\n'
 'a|Galaxy A26 5G|5000 6.7 50 13 120 2.4 1 25 2025|6/128/6590 8/128/6990 8/256/7990\n'
 'a|Galaxy A36 5G|5000 6.7 50 12 120 2.4 1 45 2025|8/128/8290 8/256/9290 12/256/10290\n'
 'a|Galaxy A56 5G|5000 6.7 50 12 120 2.9 1 45 2025|8/128/9990 8/256/10990 12/256/11990\n'
 'j|Galaxy A35 5G|5000 6.6 50 13 120 2.4 1 25 2024|8/128/8290 8/256/9290\n'
 'j|Galaxy A55 5G|5000 6.6 50 32 120 2.75 1 25 2024|8/128/9990 8/256/10990\n'
 'i|Galaxy S24 FE|4700 6.7 50 10 120 3.1 1 25 2024|8/128/16990 8/256/18490\n'
 's|Galaxy S25|4000 6.2 50 12 120 4.47 1 25 2025|12/256/22990 12/512/26490\n'
 's|Galaxy S25+|4900 6.7 50 12 120 4.47 1 45 2025|12/256/26990 12/512/30490\n'
 's|Galaxy S25 Ultra|5000 6.9 200 12 120 4.47 1 45 2025|12/256/33990 12/512/37490 12/1024/44790\n'
 'x|Xiaomi 15|5240 6.36 50 32 120 4.32 1 90 2025|12/256/24990\n'
 'x|Xiaomi 15 Ultra|5410 6.73 50 32 120 4.32 1 90 2025|16/512/34990')

LINKS = {'a': 'https://news.samsung.com/vn/galaxy-a-series-bat-tay-hieuthuhai-mang-den-trai-nghiem-ai-hang-a-cho-gioi-tre-voi-awesome-intelligence',
 'j': 'https://news.samsung.com/vn/samsung-galaxy-a55-5g-va-galaxy-a35-5g-cai-tien-an-tuong-cung-bao-mat-toan-dien-cho-nguoi-dung',
 'i': 'https://news.samsung.com/vn/galaxy-s24-series-chinh-thuc-ra-mat-s24-fe-trai-nghiem-tron-bo-tinh-nang-galaxy-ai-dang-cap',
 'samsung': 'https://news.samsung.com/vn/samsung-ra-mat-galaxy-a06-thang-hang-trai-nghiem-man-hinh-cuc-dai-giai-tri-cuc-lau-voi-dien-thoai-pho-thong-ban-chay-nhat-galaxy-a',
 's': 'https://news.samsung.com/vn/samsung-galaxy-s25-series-canh-tay-dac-luc-ai-tien-phong-thiet-lap-chuan-muc-moi-cho-dien-thoai-ai',
 'r': 'https://cellphones.com.vn/dien-thoai-xiaomi-redmi-15c.html',
 'g': 'https://www.mi.com/vn/product/redmi-14-c/buy/',
 'f': 'https://websosanh.vn/tin-tuc/danh-gia-xiaomi-redmi-note-14-4g-chinh-hang-cuc-pham-nhung-van-co-got-chan-a-sin-c4-202501140953991.htm',
 'x': 'https://viettelstore.vn/tin-tuc/dat-truoc-xiaomi-15-series'}

GAPS = [{'Mô hình': 'GNB',
  'Train (%)': 82.68,
  'Validation (%)': 80.42,
  'Test (%)': 79.58,
  'Train − Val (điểm %)': 2.26},
 {'Mô hình': 'KNN',
  'Train (%)': 82.8,
  'Validation (%)': 78.54,
  'Test (%)': 78.33,
  'Train − Val (điểm %)': 4.26},
 {'Mô hình': 'Decision Tree',
  'Train (%)': 84.11,
  'Validation (%)': 80.83,
  'Test (%)': 77.92,
  'Train − Val (điểm %)': 3.27},
 {'Mô hình': 'Majority Voting',
  'Train (%)': 84.58,
  'Validation (%)': 81.67,
  'Test (%)': 80.0,
  'Train − Val (điểm %)': 2.92}]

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
    preset_labels = {
        "Minh họa bỏ phiếu 2–1": "Minh họa bỏ phiếu 2–1 (Cao cấp)",
        "RAM 4 GB · Bộ nhớ 128 GB · CPU 1.91 GHz": "Mẫu Giá rẻ · 4 GB / 128 GB / 1.91 GHz",
        "RAM 4 GB · Bộ nhớ 256 GB · CPU 1.76 GHz": "Mẫu Tầm trung · 4 GB / 256 GB / 1.76 GHz",
        "RAM 6 GB · Bộ nhớ 256 GB · CPU 2.04 GHz": "Mẫu Cận cao cấp · 6 GB / 256 GB / 2.04 GHz",
        "RAM 16 GB · Bộ nhớ 512 GB · CPU 3.62 GHz": "Mẫu Cao cấp · 16 GB / 512 GB / 3.62 GHz",
        "Minh họa ba phiếu khác nhau": "Minh họa hòa 3 phiếu (chọn theo Validation)",
    }
    groups = [
        ("Hiệu năng và kết nối", [0, 1, 7, 8]),
        ("Màn hình và pin", [3, 6, 2, 9]),
        ("Camera và năm ra mắt", [4, 5, 10]),
    ]
    profile = st.selectbox(
        "Cấu hình mẫu",
        list(PRESETS),
        format_func=lambda name: preset_labels.get(name, name),
    )
    default = PRESETS[profile]
    values = [None] * len(FEATURES)
    with st.form("thong_so", border=False):
        for title, indices in groups:
            st.markdown(f"**{title}**")
            columns = st.columns(2)
            for pos, j in enumerate(indices):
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
        st.form_submit_button("Phân loại mức giá", type="primary", width="stretch")
    return values

def similar_phones(values, label):
    # Sai số theo thứ tự FEATURES. Mỗi dòng máy chỉ lấy một phiên bản.
    tol = np.array([4, 128, 1000, .55, 48, 16, 30, .8, .5, 30, 3])
    found = []
    for line in CATALOG.splitlines():
        key, name, specs, variants = line.split("|")
        choices = []
        for variant in variants.split():
            ram, rom, price = map(int, variant.split("/"))
            price *= 1000
            if label_price(price) != label:
                continue
            v = np.array([ram, rom, *specs.split()], dtype=float)
            d = np.abs(v - values) / tol
            hits = int((d <= 1.000001).sum())
            if hits >= 7 and d.mean() <= 1 and max(d[:2]) <= 1 and d[2] <= 1.5 and d[3] <= 1.5:
                choices.append((d.mean(), price, name, hits, v, LINKS[key]))
        if choices:
            found.append(min(choices, key=lambda row: row[:2]))
    return sorted(found, key=lambda row: row[:2])[:3]

def show_phones(values, label):
    st.divider()
    st.subheader(f"Máy cùng phân khúc · {LABELS[label]}")
    st.caption("Giá tham khảo tại Việt Nam khi ra mắt hoặc niêm yết. Giá bán hiện tại có thể khác.")
    matches = similar_phones(values, label)
    if not matches:
        st.info("Chưa có máy đủ gần trong phân khúc này. Hãy thử cấu hình khác.")
    for col, (_, price, name, hits, v, url) in zip(st.columns(max(1, len(matches))), matches):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.markdown(f"### {price:,} đ".replace(",", "."))
            st.caption(f"{hits}/11 thông số trong ngưỡng · {'5G' if v[8] else '4G'}")
            st.write(f"RAM {v[0]:g} GB · Bộ nhớ {v[1]:g} GB")
            st.write(f"Pin {v[2]:g} mAh · Sạc {v[9]:g} W")
            st.write(f"{v[3]:g} inch · {v[6]:g} Hz")
            st.markdown(f"[Nguồn giá ↗]({url})")
    with st.expander("Đối chiếu 11 thông số và cách chọn máy"):
        st.caption("Cùng phân khúc giá, ít nhất 7/11 thông số trong ngưỡng. Xếp theo trung bình độ lệch chia cho ngưỡng, tối đa 1. RAM và bộ nhớ phải trong ngưỡng, pin và màn hình lệch tối đa 1,5 lần ngưỡng. 5G chỉ khớp khi giống nhau.")
        def fmt(v):
            return [("Có" if x else "Không") if i == 8 else f"{x:g}" for i,x in enumerate(v)]
        rows = {"Thông số": FIELDS, "Bạn nhập": fmt(values)}
        rows.update({name: fmt(v) for _, _, name, _, v, _ in matches})
        rows["Sai số cho phép"] = ["4", "128", "1000", "0.55", "48", "16", "30", "0.8", "Trùng", "30", "3"]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=424)

def show_prediction(values, models):
    label, count, tie, votes, prob, neighbors, steps, n = infer(values, models)
    tally = f"{count}/3 phiếu" if not tie else "Ba phiếu khác nhau"
    st.markdown(f"""
    <div style="background:linear-gradient(115deg,#103856,#05695F);color:white;
         border-radius:16px;padding:20px 24px;margin:0 0 12px">
      <div style="color:#C7F7EA;font-size:13px;letter-spacing:0.8px">MAJORITY VOTING · {tally}</div>
      <div style="font-size:32px;font-weight:750;line-height:1.3;margin:6px 0 2px">{LABELS[label]}</div>
      <div style="font-size:17px;color:#EEFAF6">{BANDS[label]} đồng</div>
    </div>""", unsafe_allow_html=True)
    if tie:
        st.info(f"Hòa phiếu. Chọn {MODELS[PRIORITY]} theo kết quả Validation.")
    cards = st.columns(3)
    for col, (name, choice) in zip(cards, zip(["Gaussian Naive Bayes", "KNN", "Decision Tree"], votes)):
        matched = choice == label
        border = "#08776D" if matched else "rgba(128,128,128,0.35)"
        bg = "rgba(8,119,109,0.12)" if matched else "rgba(128,128,128,0.06)"
        col.markdown(
            f"""<div style="border:1px solid {border};background:{bg};border-radius:12px;
                padding:10px 12px;min-height:84px;margin:0 0 10px;
                display:flex;flex-direction:column;justify-content:space-between">
                <div style="font-size:12px;opacity:0.82;line-height:1.25">{name}</div>
                <div style="font-size:16px;font-weight:700;margin-top:6px">{LABELS[choice]}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with st.expander("GNB · Xác suất theo phân khúc"):
        st.dataframe(
            pd.DataFrame({"Phân khúc": LABELS, "Xác suất (%)": (100 * prob).round(3)}),
            hide_index=True,
            width="stretch",
            column_config={
                "Xác suất (%)": st.column_config.ProgressColumn(
                    "Xác suất (%)", min_value=0.0, max_value=100.0, format="%.2f%%"
                )
            },
        )
    with st.expander(f"KNN · {K} láng giềng gần nhất"):
        vote_counts = neighbors["Phân khúc"].value_counts()
        summary = " · ".join(f"{name}: {int(vote_counts[name])}" for name in LABELS if name in vote_counts)
        st.caption(f"Phân bố phiếu ({K} mẫu gần nhất): {summary}")
        st.dataframe(neighbors, hide_index=True, width="stretch")
    with st.expander("Decision Tree · Đường đi đến lá"):
        st.dataframe(
            pd.DataFrame(steps, columns=["Thuộc tính", "Giá trị", "So sánh", "Ngưỡng", "Mẫu"]),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Lá cuối có {n} mẫu Train → {LABELS[votes[2]]}.")
    return label

def main():
    st.set_page_config(page_title="Phân loại mức giá điện thoại", page_icon="📱", layout="wide")
    st.markdown("""<style>
    .block-container {max-width:1120px;padding-top:2.1rem;padding-bottom:2rem}
    div[data-testid="stFormSubmitButton"] button {background:#08776D;border-color:#08776D;
      color:white;font-weight:650;min-height:2.8rem;border-radius:10px}
    </style>""", unsafe_allow_html=True)
    st.title("Phân loại mức giá điện thoại")
    st.caption("11 thông số · 3 mô hình · 4 phân khúc | Dữ liệu mô phỏng, chỉ dùng cho học tập.")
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
        left, right = st.columns([1.05, 1], gap="large")
        with left:
            st.subheader("Thông số điện thoại")
            values = phone_inputs()
        with right:
            st.subheader("Kết quả phân loại")
            label = show_prediction(values, models)
        show_phones(values, label)
    with results:
        st.subheader("Kết quả trên dữ liệu mô phỏng")
        for col, title, num in zip(st.columns(3), ["Train (70%)", "Validation (20%)", "Test (10%)"], SIZES):
            col.metric(title, num)
        table = pd.DataFrame(REPORT).set_index("Mô hình")
        st.dataframe(
            table.style.format({
                "Accuracy Val": "{:.4f}",
                "Đúng trên Test": "{:d}",
                "Accuracy Test": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-macro": "{:.4f}",
            }),
            width="stretch",
        )
        st.caption(
            f"KNN: {METRIC}, K = {K} · Decision Tree: {TREE_PARAMS[0]}, "
            f"max_depth = {TREE_PARAMS[1]}, min_leaf = {TREE_PARAMS[2]} · "
            f"Hòa phiếu ưu tiên {MODELS[PRIORITY]} (Validation). "
            "Precision, Recall và F1 dùng trung bình macro."
        )
        with st.expander("Overfitting · So sánh Train, Validation và Test"):
            st.dataframe(pd.DataFrame(GAPS), hide_index=True, width="stretch")
            st.caption("KNN chọn K và khoảng cách trên Validation. Cây giới hạn độ sâu và số mẫu tối thiểu mỗi lá. KNN trên Train có tính chính mẫu đang xét.")
        chart_col, cm_col = st.columns([1.15, 1], gap="large")
        with chart_col:
            st.markdown("**So sánh Accuracy Test và F1-macro**")
            st.bar_chart(table[["Accuracy Test", "F1-macro"]], stack=False, horizontal=False)
        with cm_col:
            st.markdown("**Ma trận nhầm lẫn · Majority Voting**")
            st.dataframe(pd.DataFrame(CM, columns=LABELS, index=LABELS), width="stretch")
            st.caption("Hàng: nhãn thật · Cột: nhãn dự đoán (kết quả từ notebook trên dữ liệu mô phỏng).")

cached_load = st.cache_resource(show_spinner="Đang chuẩn bị 3 mô hình…")(load_models)
if __name__ == "__main__":
    main()
