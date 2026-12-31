"""Mục 4.7. Kiểm tra trực tiếp biểu mẫu Streamlit bằng AppTest."""
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from config import ROOT, OUT, FEATURES, FIELDS, LABELS
from main import fit, predict_one


def kiem_tra_goi_y(at, train, enc, x, price):
    # TC06. Dùng chuẩn L2 độc lập để đối chiếu tên, giá, khoảng cách và thứ tự.
    subset = train.loc[(train.price-price).abs() <= .2*price].copy()
    if subset.empty:
        assert not at.dataframe and at.info
        return []
    vector = enc.transform(pd.DataFrame([x]))[0]
    d = np.linalg.norm(enc.transform(subset)-vector, axis=1)
    expected = subset.assign(distance=d.round(3)).nsmallest(3, 'distance')
    view = at.dataframe[0].value
    assert view['Điện thoại'].tolist() == expected.model.tolist()
    assert view['Giá (INR)'].tolist() == expected.price.tolist()
    np.testing.assert_allclose(view['Khoảng cách'], expected.distance)
    return view.to_dict('records')


def main():
    train, _, test, cuts, enc, models, winners, _ = fit()
    # TC01–03. Lấy mẫu đầu tiên theo thứ tự CSV của từng lớp Test.
    cases = []
    for label in range(3):
        row = test[test.rating_class == label].iloc[0]
        x = row[FEATURES].fillna(enc.median).to_dict()
        cases.append(dict(name=row.model, x=x, price=int(row.price), label=label))
    # TC04 và TC05. Ngoài miền rồi nhập lại OnePlus để kiểm tra tính ổn định.
    default = cases[2]
    cases.append(dict(name='Ngoài miền', x=dict(default['x'], ram_capacity=64, brand_name='Khác')))
    cases.append(dict(default, name='Lặp lại OnePlus'))
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120).run()
    assert not at.exception, list(at.exception)
    keys = {label: key for key, label in FIELDS.items()}
    results = []
    for i, case in enumerate(cases, 1):
        x = case['x']
        at.selectbox[0].select(x['brand_name'])
        for item in at.number_input:
            value = x[keys[item.label]]
            item.set_value(type(item.value)(value))
        for item in at.checkbox:
            item.set_value(bool(x[keys[item.label]]))
        at.button[0].click().run()
        assert not at.exception and len(at.metric) == 2, list(at.exception)
        out = predict_one(x, enc, models, winners)
        price, label = out['price'], out['rating_class']
        assert at.metric[0].value == f'{price:,.0f} INR'
        assert at.metric[1].value == LABELS[label]
        assert bool(at.warning) == (i == 4)
        phones = kiem_tra_goi_y(at, train, enc, x, price)
        error = abs(price - case['price']) if 'price' in case else None
        results.append(dict(name=case['name'], prediction=out, error_INR=error,
                            warnings=[w.value for w in at.warning], suggestions=phones))
        print(f"TC{i:02} • {case['name']} • {price:.2f} INR • {LABELS[label]} • {len(phones)} gợi ý")
    assert results[2]['prediction'] == results[4]['prediction']
    assert results[2]['suggestions'] == results[4]['suggestions']
    for name, records in [('demo_cases', cases), ('app_test_results', results)]:
        (OUT / (name + '.json')).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print('TC06 • Đã đối chiếu danh sách gợi ý trong cả 5 lần bấm.')


if __name__ == '__main__':
    main()
