import matplotlib.pyplot as plt

from config import OUT, TASKS


# %% Bước 1 • So sánh các mô hình đã chọn với cây sâu 10, lá 1.
def report(log, models):
    mask = [str(models[r.task, r.model][2]) == r.params for r in log.itertuples()]
    selected = log.loc[mask].copy()
    print("Gap MAE = Validation − Train. Gap F1 = Train − Validation.")
    print(selected.round(4).to_string(index=False))
    print("Đối chiếu cây sâu 10 và lá tối thiểu 1")
    print(
        log[log.params == str(dict(depth=10, leaf=1))].round(4).to_string(index=False)
    )

    # %% Bước 2 • Vẽ theo K và độ sâu. Giữ cố định tham số còn lại.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for i, task in enumerate(TASKS):
        for j, alg in enumerate(["KNN", "DT"]):
            ax = axes[i, j]
            params = models[task, alg][2]
            fixed = params["metric"] if alg == "KNN" else "1 mẫu/lá tối thiểu"
            grid = [1, 3, 5, 7, 11, 15, 23] if alg == "KNN" else [3, 5, 7, 10]
            for col, label in [("train", "Train"), ("validation", "Validation")]:
                y = []
                for x in grid:
                    p = (
                        dict(k=x, metric=fixed)
                        if alg == "KNN"
                        else dict(depth=x, leaf=1)
                    )
                    y.append(
                        log.loc[(log.task == task) & (log.params == str(p)), col].item()
                    )
                ax.plot(grid, y, "o-", label=label)
            ax.set(
                title=f"{alg} • {fixed}",
                xlabel="K" if alg == "KNN" else "Độ sâu",
                ylabel="MAE (INR)" if i == 0 else "F1-macro",
            )
            ax.legend()
    fig.savefig(OUT / "overfitting.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    from main import fit

    *_, models, winners, log = fit()
    report(log, models)
