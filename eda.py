import matplotlib.pyplot as plt
import pandas as pd

from config import OUT, SOURCE


# %% Bước 1 • Quan sát cấu trúc và kiểu dữ liệu.
def buoc_1_cau_truc(d):
    print("1. Kích thước", d.shape, "• Số hãng", d.brand_name.nunique())
    print(d.head(3).to_string(index=False))
    print(d.dtypes)


# %% Bước 2 • Thống kê mô tả giá, điểm và thông số.
def buoc_2_thong_ke(d):
    print("2. Thống kê mô tả")
    print(d.describe().T.round(2).to_string())


# %% Bước 3 • Chỉ phát hiện, chưa thay đổi dữ liệu.
def buoc_3_chat_luong(d):
    print("3. Dòng trùng", d.duplicated().sum())
    print(d.isna().sum().loc[lambda x: x > 0])
    print("Giá trung vị theo tình trạng thiếu rating")
    print(d.groupby(d.rating.isna()).price.median())
    print("Tên máy cần xác minh thủ công")
    print(
        d.loc[
            d.model.isin(["Apple iPhone 9", "Apple iPhone 14 Mini"]),
            ["model", "price", "rating"],
        ]
    )


# %% Bước 4 • Trực quan hóa và lưu biểu đồ.
def buoc_4_bieu_do(d):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    d.price.plot.hist(bins=40, logy=True, ax=ax[0], color="#116865")
    ax[0].set(title="Giá (INR)", ylabel="Số máy • thang log")
    d.rating.value_counts().sort_index().plot.bar(ax=ax[1], color="#3567a4")
    ax[1].set(title="Phân bố điểm", xlabel="Rating")
    d.brand_name.value_counts().head(8).sort_values().plot.barh(
        ax=ax[2], color="#d38b42"
    )
    ax[2].set(title="8 hãng nhiều mẫu nhất", ylabel="")
    fig.savefig(OUT / "eda.png", dpi=140)
    plt.close(fig)
    print("4. Đã lưu", OUT / "eda.png")


def explore():
    d = pd.read_csv(SOURCE)
    buoc_1_cau_truc(d)
    buoc_2_thong_ke(d)
    buoc_3_chat_luong(d)
    buoc_4_bieu_do(d)


# %% Bước 5 • Ô thiếu và giá theo tình trạng thiếu rating (toàn bộ CSV).
def buoc_5_thieu(d):
    missing = d.isna().sum()
    missing = missing[missing > 0].sort_values()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    bars = ax[0].barh(missing.index, missing, color="#25679b")
    ax[0].bar_label(bars, labels=[f" {v} ({v/len(d):.1%})" for v in missing])
    ax[0].set(xlim=(0, 1.5*missing.max()), xlabel="Số ô thiếu")
    ax[1].boxplot([d.loc[d.rating.notna(), "price"], d.loc[d.rating.isna(), "price"]],
                  tick_labels=["Có rating", "Thiếu rating"])
    ax[1].set(yscale="log", ylabel="Giá (INR, thang log)")
    fig.savefig(OUT / "missing.png", dpi=150)
    plt.close(fig)


# %% Bước 6 • Spearman theo từng cặp có dữ liệu trên Train, trước khi điền trung vị.
def buoc_6_spearman():
    from config import NUM
    from tien_xu_ly import prepare
    (train, _, _), _ = prepare()
    matrix = train[NUM + ["price", "rating"]].corr(method="spearman")
    matrix.to_csv(OUT / "spearman.csv")
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    matrix.loc[NUM, ["price", "rating"]].plot.barh(ax=ax, color=["#25679b", "#128471"])
    ax.axvline(0, color="gray", linewidth=.8)
    ax.set(xlabel="Hệ số tương quan Spearman trên Train", xlim=(-1,1))
    fig.savefig(OUT / "spearman.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    explore()
    buoc_5_thieu(pd.read_csv(SOURCE))
    buoc_6_spearman()
