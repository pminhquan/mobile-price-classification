"""Mục 4.5. Hai dự đoán cố định chỉ học từ Train."""
import numpy as np
import pandas as pd
from config import OUT, LABELS
from evaluation import metrics
from tien_xu_ly import prepare


def baseline(train, test):
    # Bước 1. Trung vị tối thiểu hóa MAE, lớp đa số tối đa hóa Accuracy trên Train.
    price = train.price.median()
    label = int(train.rating_class.mode().iloc[0])
    # Bước 2. Dự đoán hằng số cho toàn bộ Test, chấm bằng cùng bộ chỉ số.
    rows = []
    for task, value in [('price', price), ('rating_class', label)]:
        pred = np.full(len(test), value)
        rows.append(dict(task=task, constant=value, **metrics(test[task], pred, task)))
    print("Trung vị (INR)", price, "• Lớp đa số", LABELS[label])
    return pd.DataFrame(rows)


if __name__ == '__main__':
    (train, _, test), _ = prepare()
    result = baseline(train, test)
    result.to_csv(OUT / 'baseline.csv', index=False)
    print(result.round(5).fillna('').to_string(index=False))
