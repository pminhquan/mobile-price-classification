from config import OUT, TASKS
from evaluation import evaluate


# %% Bước 1 • Chỉ đánh giá sau khi đã khóa tham số.
def test_final(models, test, enc):
    results, matrices = evaluate(models, test, enc)
    results.to_csv(OUT / "test.csv", index=False)
    for task in TASKS:
        print(
            results[results.task == task].dropna(axis=1).round(5).to_string(index=False)
        )

    # %% Bước 2 • Hàng thật và cột dự đoán.
    for alg, matrix in matrices.items():
        matrix.to_csv(OUT / f"confusion_{alg}.csv")
        print(alg, matrix, sep="\n")


if __name__ == "__main__":
    from main import fit

    train, val, test, cuts, enc, models, winners, log = fit()
    print("Chọn theo Validation", winners)
    test_final(models, test, enc)
