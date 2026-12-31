# 24110259 • Dự đoán giá bán và phân loại mức đánh giá điện thoại

Một cấu hình được gửi đến hai mô hình độc lập. Ứng dụng hiển thị giá ước tính theo INR và mức điểm trong V6. Mỗi nhiệm vụ so sánh KNN với Decision Tree. Cả hai cây thắng trên Validation, mỗi cây học một mục tiêu riêng.

## Mở trên PyCharm

Giải nén vào thư mục ngắn như `C:\ML`. Mở thư mục ML_Phone, chọn môi trường Python rồi chạy lần lượt trong Terminal.

```powershell
python -m pip install -r requirements.txt
python main.py
python -m streamlit run app.py
```

Có thể bấm Run trực tiếp trên app.py để mở web. Nếu trình duyệt chưa mở, bấm địa chỉ trong Terminal. Dừng bằng Ctrl+C. Dùng Python 3.12 để gần môi trường kiểm tra.

## Mở đúng phần khi vấn đáp

Bấm Ctrl+F và tìm tên hàm hoặc chữ “Bước”. Các phần có dấu # %% giúp phân biệt các bước ngay trong mã Python. Bấm Run trên file tương ứng để xem kết quả. Nên chạy vi_du.py trước để luyện tính tay.

| Cô hỏi về | Mở file | Tìm hàm hoặc xem kết quả |
|---|---|---|
| Kiểu dữ liệu, phân bố, dòng trùng, điểm thiếu | eda.py | buoc_1_cau_truc đến buoc_4_bieu_do, results/eda.png |
| Tiền xử lý | tien_xu_ly.py | buoc_1_thieu, buoc_2_trung, buoc_3_iqr, buoc_4_ma_hoa, buoc_5_minmax |
| Chia tập và hai ngưỡng | tien_xu_ly.py | chia_tap, tao_nhan |
| Trung vị và chống rò rỉ | tien_xu_ly.py | Encoder, dien_trung_vi |
| Tên và thứ tự đầu vào | config.py | FIELDS, FEATURES |
| KNN | knn.py | fit_knn, distances, nearest, phan_loai, hoi_quy |
| Entropy và Gini | decision_tree.py | entropy, gini, gain_phan_loai |
| MSE | decision_tree.py | trung_binh, mse, mse_sau_chia, giam_mse |
| Chọn ngưỡng và đi từ gốc đến lá | decision_tree.py | best_threshold, fit_tree, predict |
| Tính tay cả bốn mô hình | vi_du.py | minh_hoa_knn, minh_hoa_cay |
| Huấn luyện | train.py | fit_model. Run riêng dùng cấu hình minh họa |
| So sánh tham số | validation.py | grid, tune, doi_chieu |
| Học quá khớp | overfitting.py | report, results/overfitting.png |
| Đánh giá và bảng nhầm lẫn | test.py và evaluation.py | test_final, metrics, evaluate |
| Chạy toàn bộ | main.py | kết quả trong thư mục results |
| Một đầu vào và hai đầu ra | main.py và app.py | predict_one, nút dự đoán |

## Nguồn và giới hạn

[Smartphones Dataset trên Kaggle](https://www.kaggle.com/datasets/informrohit1/smartphones-dataset) • [Bản CSV V6 trên GitHub](https://github.com/somnath-97/Smartphone_Dataset_Analysis/blob/main/smartphones_cleaned_v6.csv)

- data/smartphones_cleaned_v6.csv giữ nguyên bản V6 đã được người đăng làm sạch. 980 mẫu, 26 cột, 46 hãng. Giá trong dữ liệu dùng INR. Chưa có căn cứ xác định rating là điểm hài lòng của khách hàng.
- data/smartphones_multitask.csv có 879 mẫu đủ hai nhãn. Bảng giữ các ô thiếu cho đến khi Encoder biến đổi. Tên máy dùng để tra cứu, rating để tạo lớp. Cả hai và hai nhãn đều bị loại khỏi đầu vào.
- Loại 101 mẫu thiếu rating có thể gây thiên lệch vì trung vị giá của chúng là 54.999 INR so với 19.990 INR ở nhóm có điểm. EDA đánh dấu hai tên máy cần xác minh. Không tự xóa hoặc thay giá do chưa có dữ liệu thay thế. Gợi ý máy chỉ để minh họa.
- Chọn 14 thuộc tính về phần cứng, kết nối và hãng để người dùng dễ nhập. Tên máy dễ gây ghi nhớ. Bỏ PCA để giữ ý nghĩa ngưỡng của cây. Hãng chưa gặp được mã hóa toàn 0. Các cột giá, điểm và phân lớp không được đưa vào X.

## Đọc kết quả

Tách theo nhóm cấu hình trùng để giảm rò rỉ. Dành khoảng 20% cho Test, dùng 25% phần còn lại để chọn tham số. Train 525, Validation 177 và Test 177. Seed 42. Mỗi nhiệm vụ có 14 cấu hình KNN và 16 cấu hình cây. Giữ ứng viên đầu tiên nếu hòa.

| Mô hình | Tham số chọn | Train | Validation | Test |
|---|---|---:|---:|---:|
| KNN giá, MAE (INR) | Manhattan K=1 | 59,61 | 10.727,28 | 6.743,52 |
| DT giá, MAE (INR) | sâu 5, lá ≥1 | 5.304,32 | 10.339,42 | 6.678,57 |
| KNN mức điểm, F1-macro | Euclidean K=1 | 0,9962 | 0,7545 | 0,7440 |
| DT mức điểm, F1-macro | sâu 7, lá ≥5 | 0,8919 | 0,7883 | 0,8202 |

KNN tự gặp chính nó trên Train ở K=1 nên kết quả Train lạc quan. Khi cây phân loại sâu 10, lá 1, F1 Train đạt 0,974 nhưng Validation chỉ 0,744. Giới hạn sâu 7 và lá 5 cải thiện Validation. Cây giá còn chênh MAE khoảng 5.035 INR. Chưa thể kết luận hết overfitting. Test chỉ để đánh giá sau khi chốt hai mô hình. Một lần chia tập chưa đo được độ ổn định qua nhiều lần lấy mẫu.

Giữ cấu hình mặc định trong app.py để thử OnePlus 11 5G. Kết quả dự kiến 53.844 INR và mức Cao. Bản ghi có giá 54.999 INR và 89 điểm. Gợi ý lấy tối đa ba máy Train trong ±20% giá dự đoán, xếp theo khoảng cách Euclidean.

Xem CONG_THUC.md để ôn các công thức và đối chiếu ví dụ. Các bảng kết quả được tạo với Python 3.12, pandas 2.2.3 và scikit-learn 1.8.0.
