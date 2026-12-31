import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

from config import LABELS


# %% Bước 1 • Hồi quy đo sai số giá, phân loại tính trung bình đều ba lớp.
def metrics(y, pred, task):
    if task == "price":
        return dict(
            MAE=mean_absolute_error(y, pred),
            RMSE=np.sqrt(mean_squared_error(y, pred)),
            R2=r2_score(y, pred),
        )
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="macro", labels=[0, 1, 2], zero_division=0
    )
    return dict(Accuracy=accuracy_score(y, pred), Precision=p, Recall=r, F1_macro=f)


# %% Bước 2 • Lập bảng chỉ số và ma trận nhầm lẫn.
def evaluate(models, test, encoder):
    from train import predict

    rows, matrices = [], {}
    for (task, alg), model in models.items():
        out = predict(model, test, encoder)
        rows.append(dict(task=task, model=alg, **metrics(test[task], out, task)))
        if task == "rating_class":
            cm = confusion_matrix(test[task], out, labels=[0, 1, 2])
            matrices[alg] = pd.DataFrame(cm, index=LABELS, columns=LABELS)
    return pd.DataFrame(rows), matrices
