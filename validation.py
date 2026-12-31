from itertools import product

import numpy as np
import pandas as pd

import knn
from config import TASKS
from evaluation import metrics
from train import fit_model, predict


# %% Bước 1 • Các tham số cần thử.
def grid(alg):
    if alg == "KNN":
        for k, metric in product(knn.K_VALUES, ["Euclidean", "Manhattan"]):
            yield dict(k=k, metric=metric)
    else:
        for depth, leaf in product([3, 5, 7, 10], [1, 5, 10, 20]):
            yield dict(depth=depth, leaf=leaf)


# %% Bước 2 • Chỉ chấm trên Train và Validation.
def tune(train, val, enc):
    models, winners, rows = {}, {}, []
    cache = {}
    for task in TASKS:
        name = "MAE" if task == "price" else "F1_macro"
        best_task = np.inf
        for alg in ["KNN", "DT"]:
            best = np.inf
            for params in grid(alg):
                model = fit_model(train, enc, task, alg, params)
                if alg == "KNN":
                    # Cùng X và khoảng cách nên chỉ cần sắp xếp một lần cho mọi K.
                    ref, y = model[3]
                    metric = params["metric"]
                    if metric not in cache:
                        cache[metric] = [
                            knn.nearest(
                                knn.distances(enc.transform(d), ref, metric),
                                max(knn.K_VALUES),
                            )
                            for d in (train, val)
                        ]
                    vote = knn.hoi_quy if task == "price" else knn.phan_loai
                    out_train, out_val = [
                        vote(ids[:, : params["k"]], y) for ids in cache[metric]
                    ]
                else:
                    out_train = predict(model, train, enc)
                    out_val = predict(model, val, enc)
                tr = metrics(train[task], out_train, task)
                va = metrics(val[task], out_val, task)
                a, b = tr[name], va[name]
                # Bước 3 • MAE nhỏ tốt hơn, F1-macro lớn tốt hơn.
                loss = b if task == "price" else -b
                gap = b - a if task == "price" else a - b
                rows.append(
                    dict(
                        task=task,
                        model=alg,
                        params=str(params),
                        metric=name,
                        train=a,
                        validation=b,
                        gap=gap,
                        accuracy_val=va.get("Accuracy"),
                    )
                )
                if loss < best:
                    best = loss
                    models[task, alg] = model
                if loss < best_task:
                    best_task = loss
                    winners[task] = alg
    return models, winners, pd.DataFrame(rows)


# %% Bước 4 • So sánh với cách chọn K bằng Accuracy ở buổi 11.
def doi_chieu(log):
    k = log[(log.task == "rating_class") & (log.model == "KNN")]
    for metric in ["accuracy_val", "validation"]:
        row = k.loc[k[metric].idxmax()]
        print(
            "Accuracy" if metric == "accuracy_val" else "F1-macro",
            row.params,
            round(row[metric], 5),
        )


if __name__ == "__main__":
    from config import OUT
    from tien_xu_ly import Encoder, prepare

    (train, val, _), _ = prepare()
    models, winners, log = tune(train, val, Encoder(train))
    log.to_csv(OUT / "validation.csv", index=False)
    doi_chieu(log)
    print("Đã chốt", winners)
