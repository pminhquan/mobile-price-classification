import decision_tree as dt
import knn


# %% Bước 1 • Chỉ dùng Train để xây mô hình.
def fit_model(train, enc, task, alg, params):
    X = enc.transform(train, scale=alg == "KNN")
    y = train[task].to_numpy()
    if alg == "KNN":
        fitted = knn.fit_knn(X, y)
    else:
        fitted = dt.fit_tree(X, y, task, **params)
    return alg, task, params, fitted


# %% Bước 2 • Dự đoán bằng đúng cách biến đổi đã học.
def predict(model, frame, enc):
    alg, task, params, fitted = model
    X = enc.transform(frame, scale=alg == "KNN")
    if alg == "KNN":
        ref, y = fitted
        return knn.predict(X, ref, y, task, **params)
    return dt.predict(fitted, X)


if __name__ == "__main__":
    from config import TASKS
    from tien_xu_ly import Encoder, prepare

    (train, _, _), _ = prepare()
    enc = Encoder(train)
    for task in TASKS:
        for alg, params in [
            ("KNN", dict(k=3, metric="Euclidean")),
            ("DT", dict(depth=3, leaf=5)),
        ]:
            model = fit_model(train, enc, task, alg, params)
            print("Huấn luyện minh họa", task, alg, params, "• Số mẫu", len(train))
    print("Xem validation.py để chọn tham số chính thức.")
