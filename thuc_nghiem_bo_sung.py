"""Mục 4.4.1 và 4.6. Giữ nguyên mô hình chính trong main.py."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import decision_tree as dt
from config import OUT, SEED, FEATURES
from tien_xu_ly import prepare, Encoder
from train import predict
from validation import tune, grid
from evaluation import metrics
from baseline import baseline

SEEDS = [SEED, 7, 21, 63, 84]


def chon_cay_log(train, val, enc):
    # Bước 1. Biến đổi giá Train, cây giữ đơn vị gốc của các đặc trưng.
    x, xv = enc.transform(train, False), enc.transform(val, False)
    z = np.log1p(train.price.to_numpy())
    best = np.inf
    rows = []
    # Bước 2. Chọn tham số theo MAE Validation sau khi hoàn nguyên về INR.
    for params in grid("DT"):
        tree = dt.fit_tree(x, z, "price", **params)
        pred = np.expm1(dt.predict(tree, xv))
        mae = metrics(val.price, pred, "price")["MAE"]
        rows.append(dict(**params, MAE_val=mae))
        if mae < best:
            best, selected, config = mae, tree, params
    return selected, config, rows


def phan_tich_sai_so(train, test, outputs):
    # Mục 4.4.1. Lấy mốc giá từ Train, không học mốc trên Test.
    q = train.price.quantile([.25, .50, .75]).tolist()
    data = test[['model', 'price', 'rating_class']].copy()
    data['band'] = pd.cut(data.price, [-np.inf, *q, np.inf], labels=['Q1','Q2','Q3','Q4'])
    for (task, alg), pred in outputs.items():
        data[task + '_' + alg] = pred
        if task == 'price':
            data['error_' + alg] = pred - data.price
    data.to_csv(OUT / 'error_by_phone.csv', index=False)
    rows = []
    for band, part in data.groupby('band', observed=True):
        row = dict(band=band, n=len(part))
        for alg in ['KNN', 'DT', 'DT-log']:
            err = part['error_' + alg]
            row['MAE_' + alg] = err.abs().mean()
            row['bias_' + alg] = err.mean()
        rows.append(row)
    table = pd.DataFrame(rows).set_index('band')
    table.to_csv(OUT / 'error_by_band.csv')
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    ax[0].scatter(data.price, data.price_DT, alpha=.6, color='#107466')
    limit = max(data.price.max(), data.price_DT.max())
    ax[0].plot([0,limit], [0,limit], '--', color='gray')
    ax[0].set(xlabel='Giá thật (INR)', ylabel='Dự đoán DT (INR)')
    table[['MAE_KNN','MAE_DT']].plot.bar(ax=ax[1], rot=0, color=['#28689b','#12957c'])
    ax[1].set(xlabel='Nhóm giá theo tứ phân vị Train', ylabel='MAE (INR)')
    fig.savefig(OUT / 'error_by_band.png', dpi=150)
    plt.close(fig)
    return q


def run_seed(seed):
    # Bước 3. Chia theo nhóm, học lại ngưỡng lớp và Encoder cho từng seed.
    (train, val, test), cuts = prepare(seed=seed)
    enc = Encoder(train)
    models, winners, log = tune(train, val, enc)
    tree, params, log_grid = chon_cay_log(train, val, enc)
    # Bước 4. Chỉ mở Test sau khi khóa cấu hình theo Validation.
    outputs = {key: predict(model, test, enc) for key, model in models.items()}
    outputs['price', 'DT-log'] = np.expm1(dt.predict(tree, enc.transform(test, False)))
    rows = []
    for (task, alg), pred in outputs.items():
        cfg = params if alg == 'DT-log' else models[task, alg][2]
        rows.append(dict(seed=seed, task=task, model=alg, params=str(cfg),
                         winner_main=winners[task], train=len(train), val=len(val),
                         test=len(test), cut1=cuts[0], cut2=cuts[1],
                         **metrics(test[task], pred, task)))
    if seed == SEED:
        baseline(train, test).to_csv(OUT / 'baseline.csv', index=False)
        q = phan_tich_sai_so(train, test, outputs)
        pd.DataFrame(log_grid).to_csv(OUT / 'log_grid.csv', index=False)
        stats = dict(seed=seed, cuts=cuts, price_quartiles=q, features=enc.names,
                     median=enc.median.to_dict(), train_missing=train[FEATURES].isna().sum().to_dict(),
                     groups=len(pd.concat([train,val,test])[FEATURES].drop_duplicates()),
                     main_candidates=len(log), winners=winners)
        for name, obj in [('stats', stats), ('log_seed42', rows[-1])]:
            (OUT / (name + '.json')).write_text(json.dumps(obj, indent=2), encoding='utf-8')
    print('Seed', seed, '•', winners, flush=True)
    return rows


def main():
    # Bước 5. Trung bình và độ lệch chuẩn mẫu qua 5 lần chia có thể giao nhau.
    results = pd.DataFrame([r for seed in SEEDS for r in run_seed(seed)])
    results.to_csv(OUT / 'repeated_holdout.csv', index=False)
    cols = ['MAE','RMSE','R2','Accuracy','Precision','Recall','F1_macro']
    summary = results.groupby(['task','model'])[cols].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(OUT / 'summary.csv')
    print(summary.round(5).fillna('').to_string())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, metric, title in zip(axes, ['MAE','F1_macro'], ['MAE giá (INR)', 'F1-macro mức đánh giá']):
        for alg, part in results.dropna(subset=[metric]).groupby('model'):
            ax.plot(part.seed.astype(str), part[metric], 'o-', label=alg)
        ax.set(xlabel='Seed', ylabel=title)
        ax.legend()
    fig.savefig(OUT / 'repeated_holdout.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
