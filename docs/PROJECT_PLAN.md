# Kế hoạch dự án

## 1. Phạm vi dự án

- Đề tài: **Mobile Phone Price Classification Using Multiple Machine Learning Models**.
- Bài toán: phân loại điện thoại di động thành 4 phân khúc giá (`0`: Giá rẻ, `1`: Tầm trung, `2`: Cận cao cấp, `3`: Cao cấp) dựa trên 11 thông số kỹ thuật.
- Mô hình triển khai (tự xây dựng bằng NumPy):
  - Gaussian Naive Bayes (GNB)
  - K-Nearest Neighbors (KNN)
  - Decision Tree
  - Majority Voting kết hợp ba mô hình trên (xử lý hòa 3 phiếu theo kết quả Validation)
- Giao diện demo cục bộ bằng Streamlit (`app_gia_dien_thoai.py`).
- Ngoài phạm vi: không mở rộng thêm thuật toán khác, không dùng Deep Learning, Docker, cơ sở dữ liệu, API backend riêng hay CI/CD.

## 2. Thành phần và tiến trình triển khai hiện tại

| Chặng | Nội dung chính | Thành phần tương ứng |
| :--- | :--- | :--- |
| 1 | Chuẩn bị môi trường và dữ liệu | `requirements.txt`, `mobile_price_classification.csv` |
| 2 | EDA và tiền xử lý 5 bước | `Mobile_Price_Classification.ipynb` (Phần 1–2) |
| 3 | Xây dựng 3 mô hình NumPy và chọn tham số trên Validation | `Mobile_Price_Classification.ipynb` (Phần 3–5) |
| 4 | Majority Voting, đánh giá cuối trên Test và minh họa từng bước | `Mobile_Price_Classification.ipynb` (Phần 6–8) |
| 5 | Giao diện demo Streamlit, kiểm thử và hoàn thiện tài liệu | `app_gia_dien_thoai.py`, `README.md`, `docs/PROJECT_PLAN.md` |

## 3. Quy tắc dữ liệu và tiền xử lý

- Dữ liệu đang dùng chính: `mobile_price_classification.csv` (2.400 mẫu mô phỏng, 11 đặc trưng + `price_vnd` + `price_range`). Dữ liệu chỉ phục vụ học tập, chưa phản ánh giá thị trường thực tế.
- Thư mục `data/raw/`, `notebooks/01_eda.ipynb` và `results/eda/` từ giai đoạn khảo sát dataset Kaggle ban đầu (2.000 mẫu train, 1.000 mẫu test không nhãn) được giữ nguyên, chưa xóa.
- Không chỉnh sửa dữ liệu gốc; loại bỏ cột `price_vnd` khỏi tập đặc trưng `X` để tránh rò rỉ nhãn (`target leakage`).
- Chia cố định tập Train / Validation / Test theo tỷ lệ `70% / 20% / 10%` có phân tầng (`stratify`) với `SEED = 42`.
- Các tham số điền giá trị thiếu (`train_fill`) và chuẩn hóa Min–Max chỉ `fit` trên tập Train, sau đó áp dụng cho Validation, Test và mẫu nhập mới.
- Chỉ dùng tập Test ở bước đánh giá cuối cùng.

## 4. Quy tắc đánh giá

- Cả ba mô hình và Majority Voting đều được huấn luyện và đánh giá trên cùng bộ Train / Validation / Test và cùng quy trình tiền xử lý.
- Sử dụng chung bộ chỉ số phân loại đa lớp: Accuracy, Precision macro, Recall macro, F1-macro và Confusion Matrix.
- Siêu tham số (K và metric của KNN; tiêu chí, độ sâu tối đa và số mẫu tối thiểu mỗi lá của Decision Tree) cùng mô hình ưu tiên khi hòa 3 phiếu được chốt trên tập Validation trước khi đánh giá Test.

## 5. Quy tắc làm việc với Git

- Làm việc trên nhánh `develop`, không chỉnh sửa trực tiếp nhánh `main`.
- Không tự ý commit, push hoặc merge branch khi chưa kiểm tra và có xác nhận.
- Không đưa môi trường ảo (`.venv/`), cache Python, file `.log`, file tạm hoặc thông tin bí mật lên GitHub.
- Kiểm tra quyền phân phối trước khi đưa bất kỳ file dataset CSV nào lên repository công khai.
