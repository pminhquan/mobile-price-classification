"""Bấm Run trong PyCharm hoặc chạy bằng streamlit run."""

import sys
from pathlib import Path

if __name__ == "__main__":
    from streamlit.runtime import exists

    if not exists():
        # Chạy bằng đúng Python mà PyCharm đang chọn.
        import socket

        from streamlit.web import cli

        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", 8501))
            except OSError:
                sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        print(f"Streamlit  http://127.0.0.1:{port}", flush=True)
        sys.argv = [
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--browser.serverAddress=127.0.0.1",
            f"--browser.serverPort={port}",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ]
        import threading
        import time
        import webbrowser
        from urllib.request import urlopen

        def open_browser():
            url = f"http://127.0.0.1:{port}"
            for _ in range(100):
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            webbrowser.open(url)
                            return
                except OSError:
                    time.sleep(0.2)

        threading.Thread(target=open_browser, daemon=True).start()
        raise SystemExit(cli.main())

import numpy as np
import pandas as pd
import streamlit as st

from config import FIELDS, LABELS, SOURCE
from knn import distances
from main import fit, predict_one

st.set_page_config(page_title="Điện thoại • Hai dự đoán", layout="wide")


@st.cache_resource
def load(version):
    train, _, _, cuts, enc, models, winners, _ = fit()
    return train, cuts, enc, models, winners


train, cuts, enc, models, winners = load(SOURCE.stat().st_mtime_ns)
st.caption("SMARTPHONES V6   •   KNN & DECISION TREE")
st.title("Ước tính giá và mức đánh giá")
st.write(
    "Nhập một cấu hình để nhận hai dự đoán. Giá theo dữ liệu Ấn Độ, đơn vị rupee (INR)."
)
with st.form("phone"):
    cols = st.columns(3)
    x = {
        "brand_name": cols[0].selectbox(
            "Hãng", enc.brands + ["Khác"], index=enc.brands.index("oneplus")
        )
    }
    defaults = [12, 256, 3.2, 5000, 100, 6.7, 120, 50, 16, 1440, 3216, 1, 1]
    for i, ((key, label), default) in enumerate(zip(FIELDS.items(), defaults), 1):
        col = cols[i % 3]
        if key.startswith("has_"):
            x[key] = int(col.checkbox(label, value=True))
        else:
            step = 0.01 if isinstance(default, float) else 1
            x[key] = col.number_input(
                label,
                min_value=0 if key == "fast_charging" else step,
                value=default,
                step=step,
            )
    submit = st.form_submit_button("Dự đoán cả hai kết quả", type="primary")

if submit:
    outside = [
        FIELDS[k] for k in FIELDS if not train[k].min() <= x[k] <= train[k].max()
    ]
    if outside or x["brand_name"] not in enc.brands:
        items = outside + (
            ["Hãng chưa có trong Train"] if x["brand_name"] not in enc.brands else []
        )
        st.warning(
            f"Ngoài phạm vi Train: {', '.join(items)}. Kết quả có thể kém chính xác."
        )
    out = predict_one(x, enc, models, winners)
    a, b = st.columns(2)
    a.metric("Giá dự đoán • " + winners["price"], f"{out['price']:,.0f} INR")
    b.metric("Mức đánh giá • " + winners["rating_class"], LABELS[out["rating_class"]])
    st.caption(
        f"Thấp ≤ {cuts[0]}  ·  Trung bình {cuts[0] + 1}–{cuts[1]}  ·  Cao ≥ {cuts[1] + 1}. "
        "Các mức tương đối trong V6. Giá không phải báo giá hiện hành."
    )
    st.subheader("Máy tương tự trong tập Train")
    subset = train[(train.price - out["price"]).abs() <= 0.2 * out["price"]].copy()
    if len(subset):
        d = distances(
            enc.transform(pd.DataFrame([x])), enc.transform(subset), "Euclidean"
        )[0]
        subset["Khoảng cách"] = np.round(d, 3)
        subset = subset.nsmallest(3, "Khoảng cách")
        view = subset[
            [
                "model",
                "price",
                "ram_capacity",
                "internal_memory",
                "battery_capacity",
                "screen_size",
                "Khoảng cách",
            ]
        ]
        st.dataframe(
            view.rename(
                columns={**FIELDS, "model": "Điện thoại", "price": "Giá (INR)"}
            ),
            hide_index=True,
            column_config={
                "Điện thoại": st.column_config.TextColumn(
                    "Điện thoại", width="large"
                ),
                "Giá (INR)": st.column_config.NumberColumn(
                    "Giá (INR)", format="%,d"
                ),
                "Khoảng cách": st.column_config.NumberColumn(
                    "Khoảng cách", format="%.3f"
                ),
            },
        )
        st.caption(
            "Lọc trong ±20% giá dự đoán rồi xếp theo khoảng cách Euclidean. Khoảng cách nhỏ hơn là gần hơn."
        )
    else:
        st.info("Không có máy trong khoảng ±20% giá dự đoán.")
