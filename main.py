import pandas as pd

from config import FEATURES, LABELS, OUT, TASKS
from tien_xu_ly import Encoder, bao_cao, prepare
from train import predict
from validation import doi_chieu, tune


def fit(save=False):
    (train, val, test), cuts = prepare(save)
    enc = Encoder(train)
    models, winners, log = tune(train, val, enc)
    return train, val, test, cuts, enc, models, winners, log


def predict_one(sample, enc, models, winners):
    frame = pd.DataFrame([sample])[FEATURES]
    return {t: predict(models[t, winners[t]], frame, enc)[0].item() for t in TASKS}


if __name__ == "__main__":
    from decision_tree import bang_gain
    from eda import explore
    from overfitting import report
    from test import test_final

    print("1. EDA")
    explore()
    print("2. Tiền xử lý và chia tập")
    parts, cuts = prepare(True)
    train, val, test = parts
    enc = Encoder(train)
    bao_cao(parts, cuts, enc)

    print("3. Bảng Gain của từng thuộc tính ở gốc")
    table = bang_gain(
        enc.transform(train, False),
        train.price.to_numpy(),
        train.rating_class.to_numpy(),
        enc.names,
    )
    table.to_csv(OUT / "gain_goc.csv", index=False)
    for key in ["info_gain", "gini_gain", "giam_mse"]:
        print(table.loc[table[key].idxmax(), ["thuoc_tinh", "nguong", key]].to_dict())

    print("4. Huấn luyện và chọn trên Validation")
    models, winners, log = tune(train, val, enc)
    log.to_csv(OUT / "validation.csv", index=False)
    doi_chieu(log)
    print("Đã chốt", winners)

    print("5. Kiểm tra overfitting")
    report(log, models)
    print("6. Test")
    test_final(models, test, enc)
    print("7. Dự đoán hai đầu ra")
    sample = test.iloc[0]
    pred = predict_one(sample[FEATURES].to_dict(), enc, models, winners)
    print(sample.model, round(pred["price"]), "INR", LABELS[pred["rating_class"]])
    print("Giá và mức thật", sample.price, "INR", LABELS[sample.rating_class])
