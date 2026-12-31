import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import FEATURES, NUM, OUT, OUTPUT, SEED, SOURCE


# %% Bước 1 • Dữ liệu thiếu. Trung vị chỉ được học sau khi chia tập.
def buoc_1_thieu(raw):
    df = raw.dropna(subset=["price", "rating"]).copy()
    df.loc[df.fast_charging_available == 0, "fast_charging"] = 0
    df[NUM] = df[NUM].astype(float)
    return df


# %% Bước 2 • Xóa dòng trùng hoàn toàn. Giữ các máy khác tên cùng cấu hình.
def buoc_2_trung(df):
    return df.drop_duplicates().copy()


# %% Chia tập trước khi tính bất kỳ thống kê học từ dữ liệu nào.
def chia_tap(df, seed=SEED):
    # Các cấu hình giống hệt nhau cùng thuộc một tập.
    groups = df.groupby(FEATURES, dropna=False).ngroup()

    def split(part, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        a, b = next(splitter.split(part, groups=groups.loc[part.index]))
        return part.iloc[a], part.iloc[b]

    dev, test = split(df, 0.2)
    train, val = split(dev, 0.25)
    parts = [train, val, test]
    sets = [set(groups.loc[p.index]) for p in parts]
    assert sum(map(len, sets)) == len(set.union(*sets))
    return parts


def tao_nhan(train, df):
    # Chọn hai biên nguyên có tần suất tích lũy gần 1/3 và 2/3 nhất.
    freq = train.rating.value_counts(normalize=True).sort_index().cumsum()
    cuts = [int((freq - q).abs().idxmin()) for q in (1 / 3, 2 / 3)]
    assert cuts[0] < cuts[1]
    df["rating_class"] = np.searchsorted(cuts, df.rating, side="left")
    return cuts


def prepare(save=False, seed=SEED):
    raw = pd.read_csv(SOURCE)
    df = buoc_2_trung(buoc_1_thieu(raw))
    parts = chia_tap(df, seed)
    cuts = tao_nhan(parts[0], df)
    for name, part in zip(["Train", "Validation", "Test"], parts):
        df.loc[part.index, "split"] = name
    if save:
        df[["model"] + FEATURES + ["rating", "price", "rating_class", "split"]].to_csv(
            OUTPUT, index=False
        )
    return [df.loc[p.index].copy() for p in parts], cuts


def dien_trung_vi(frame, median):
    return frame[NUM].astype(float).fillna(median)


# %% Bước 3 • Q1, Q3 và IQR trên Train. Gắn cờ để rà soát, không tự xóa.
def buoc_3_iqr(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flags = (x < low) | (x > high)
    return pd.DataFrame(
        dict(Q1=q1, Q3=q3, IQR=iqr, duoi=low, tren=high, so_co=flags.sum())
    )


# %% Bước 4 • Biến nhị phân thành 0/1, mỗi hãng Train một cột.
def buoc_4_ma_hoa(frame, brands):
    return (frame.brand_name.to_numpy()[:, None] == np.array(brands)).astype(float)


# %% Bước 5 • KNN dùng Min–Max, cây giữ đơn vị gốc.
def buoc_5_minmax(x, low, span):
    return (x - low) / span


class Encoder:
    def __init__(self, train):
        self.median = train[NUM].median()
        filled = dien_trung_vi(train, self.median)
        self.iqr = buoc_3_iqr(filled.assign(price=train.price))
        self.brands = sorted(train.brand_name.unique())
        self.names = NUM + self.brands
        self.low = filled.min()
        self.span = (filled.max() - self.low).replace(0, 1)
        assert not set(FEATURES) & {"price", "rating", "rating_class", "model", "split"}

    def transform(self, frame, scale=True):
        x = dien_trung_vi(frame, self.median)
        brand = buoc_4_ma_hoa(frame, self.brands)
        if scale:
            x = buoc_5_minmax(x, self.low, self.span)
        return np.column_stack([x.to_numpy(), brand])


def bao_cao(parts, cuts, enc):
    raw = pd.read_csv(SOURCE)
    df = buoc_1_thieu(raw)
    print("1. Loại dòng thiếu nhãn", len(raw) - len(df))
    print("2. Số dòng trùng hoàn toàn", df.duplicated().sum())
    print("Train / Validation / Test", [len(d) for d in parts], "• Ngưỡng", cuts)
    print("Trung vị Train dùng điền ô trống", enc.median.to_dict())
    print("3. Kiểm tra IQR trên Train", enc.iqr, sep="\n")
    enc.iqr.to_csv(OUT / "iqr_train.csv")
    print("4. Số cột hãng", len(enc.brands), "• Tổng số cột X", len(enc.names))
    print("5. Min–Max của 3 dòng Train đầu")
    print(
        pd.DataFrame(enc.transform(parts[0].head(3)), columns=enc.names)[NUM].T.round(4)
    )
    for part in parts:
        assert np.isfinite(enc.transform(part)).all()
    data = pd.concat(parts)
    print(pd.crosstab(data.split, data.rating_class))


if __name__ == "__main__":
    parts, cuts = prepare(True)
    bao_cao(parts, cuts, Encoder(parts[0]))
