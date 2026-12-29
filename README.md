# Mobile Phone Price Classification Using Multiple Machine Learning Models

Đồ án cuối kỳ môn Machine Learning về bài toán phân loại điện thoại thành 4 phân khúc giá (`0`: Giá rẻ, `1`: Tầm trung, `2`: Cận cao cấp, `3`: Cao cấp) từ 11 thông số kỹ thuật.

## Phạm vi hiện tại

- Ba mô hình tự xây dựng bằng NumPy: Gaussian Naive Bayes (GNB), K-Nearest Neighbors (KNN) và Decision Tree.
- Kết hợp dự đoán bằng Majority Voting (ưu tiên mô hình có kết quả tốt nhất trên Validation khi hòa 3 phiếu).
- Giao diện demo cục bộ bằng Streamlit.

## Thành phần chính

```text
mobile-price-classification/
├── Mobile_Price_Classification.ipynb   # Notebook huấn luyện, đánh giá và xuất ứng dụng Streamlit
├── app_gia_dien_thoai.py               # Giao diện demo Streamlit
├── mobile_price_classification.csv     # Dataset mô phỏng 2.400 mẫu, 11 đặc trưng (dùng cho học tập)
├── data/
│   ├── raw/                            # Dữ liệu gốc Kaggle (giữ lại từ giai đoạn khảo sát ban đầu)
│   └── processed/
├── notebooks/
│   └── 01_eda.ipynb                    # Notebook EDA cho bộ dữ liệu Kaggle
├── results/
│   └── eda/                            # Biểu đồ EDA của bộ dữ liệu Kaggle
├── docs/
│   └── PROJECT_PLAN.md                 # Phạm vi và quy tắc triển khai dự án
├── src/
│   └── models/
├── saved_models/
├── tests/
├── README.md
├── requirements.txt
└── .gitignore
```

Lưu ý: `mobile_price_classification.csv` là dữ liệu mô phỏng phục vụ học tập, chưa phản ánh giá thị trường thực tế.

## Yêu cầu và cài đặt môi trường

- Python `3.12` (các thư viện gồm `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `ipykernel`, `nbformat`, `nbclient`, `streamlit>=1.50`).

1. Clone repository và chuyển sang nhánh `develop`:

```powershell
git clone https://github.com/pminhquan/mobile-price-classification.git
cd mobile-price-classification
git checkout develop
```

2. Tạo và kích hoạt môi trường ảo Python 3.12:

- Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

- Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

3. Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

## Hướng dẫn chạy

### Chạy giao diện Streamlit

Chạy lệnh sau tại thư mục gốc dự án (`app_gia_dien_thoai.py` tự tìm `mobile_price_classification.csv` trong cùng thư mục chứa script):

```bash
python -m streamlit run app_gia_dien_thoai.py
```

Ứng dụng gồm 2 tab:
- **Dự đoán:** chọn cấu hình mẫu hoặc nhập 11 thông số, xem kết quả Majority Voting, phiếu của 3 mô hình và phần giải thích chi tiết của GNB, KNN, Decision Tree.
- **Đánh giá mô hình:** xem kích thước chia tập, bảng chỉ số trên Validation/Test, biểu đồ so sánh Accuracy Test và F1-macro, cùng ma trận nhầm lẫn của Majority Voting.

### Chạy notebook

Mở `Mobile_Price_Classification.ipynb` bằng Jupyter hoặc VS Code (chọn kernel `.venv`), đảm bảo thư mục làm việc là thư mục gốc dự án (chứa `mobile_price_classification.csv`) rồi chạy các cell.

Mặc định ở Cell 81, `MO_GIAO_DIEN = False` để khi chạy **Run All** không tự động khởi chạy Streamlit dưới nền. Nếu muốn mở giao diện trực tiếp từ notebook, tích chọn `MO_GIAO_DIEN = True` rồi chạy lại Cell 81.
