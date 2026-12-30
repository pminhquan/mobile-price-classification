# Phân loại mức giá điện thoại

Giải nén vào thư mục ngắn, ví dụ `C:\ML`. Mở Terminal tại thư mục này. Nếu máy đã có đủ thư viện, chỉ cần lệnh thứ hai.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app_gia_dien_thoai.py
```

Mở Local URL trong Terminal. Dừng bằng Ctrl+C. Hoặc chạy notebook trong PyCharm với CSV gốc cùng thư mục. Ô cuối bật Streamlit. Chỉ chạy một cách mỗi lần. Phần 9.4 tạo lại tệp Python, hãy lưu các sửa đổi giao diện trong notebook.

## Demo trong một phút

1. Chọn mẫu Cận cao cấp 6 GB / 256 GB và bấm Phân loại mức giá. Xem ba phiếu và cuộn xuống dưới biểu mẫu. Ba gợi ý là Galaxy A55 5G, A36 5G và A35 5G. Mở bảng đối chiếu để so sánh từng thông số.
2. Chọn mẫu Cao cấp 16 GB / 512 GB, năm 2016. Không có máy đủ gần. Đây là cách giao diện tránh đề xuất sai nhu cầu.
3. Chọn mẫu hòa phiếu. Decision Tree được ưu tiên vì Accuracy Validation cao nhất trong ba mô hình đơn. Mở tab Đánh giá mô hình để xem chênh lệch Train và Validation.

## Hai bộ dữ liệu

- `mobile_price_classification.csv` là bộ mô phỏng 2.400 mẫu của BTVN 100GB. Chia phân tầng 70/20/10. Giá và nhãn không nằm trong 11 biến đầu vào. Phần 2 học giá trị điền thiếu và Min–Max từ Train. Việc này ngăn rò rỉ dữ liệu.
- `danh_muc_dien_thoai.csv` là bản xuất để xem, gồm 32 phiên bản của 15 dòng máy. Cột price_source dẫn đến nguồn giá. Ứng dụng dùng bản nhúng CATALOG và LINKS trong phần 9.4 để chạy ngoại tuyến. Sửa riêng CSV danh mục sẽ không cập nhật ứng dụng. Giá tham khảo khi ra mắt hoặc niêm yết ở Việt Nam, không phải báo giá trực tiếp.
- Gợi ý chỉ xét máy thuộc phân khúc đã dự đoán theo các mốc 4, 8 và 15 triệu đồng. So sánh sai lệch tuyệt đối theo ngưỡng từng trường hiển thị trong ứng dụng. Chọn tối đa 3 dòng máy khác nhau. Các ngưỡng do người thiết kế đặt, chưa được kiểm chứng bằng khảo sát. Số thông số đạt ngưỡng không phải xác suất dự đoán.

## Hạn chế học quá khớp

| Mô hình | Train | Validation | Test | Train trừ Validation (điểm %) |
|---|---:|---:|---:|---:|
| GNB | 82,68% | 80,42% | 79,58% | 2,26 |
| KNN | 82,80% | 78,54% | 78,33% | 4,26 |
| Decision Tree | 84,11% | 80,83% | 77,92% | 3,27 |
| Voting | 84,58% | 81,67% | 80,00% | 2,92 |

Chênh lệch lấy từ số chưa làm tròn. Xem mục 7.1 trong notebook.

- Phần 3, GNB dùng giả định phân phối Gaussian và độc lập có điều kiện. Không có bước điều chuẩn riêng. Sàn phương sai để ổn định tính toán.
- Phần 4, bước 3–4 thử 7 giá trị K với 2 khoảng cách trên Validation. Manhattan K=15 giảm độ nhạy với từng điểm riêng lẻ so với K=1. Accuracy Train của KNN có tính chính mẫu đang xét.
- Phần 5, hàm fit_tree dừng phân nhánh khi đạt độ sâu tối đa, nút thuần, không đủ mẫu hoặc không có lợi ích đáng kể. Validation chọn Gini, độ sâu 8 và tối thiểu 5 mẫu mỗi lá từ 24 cấu hình. Đây là cắt tỉa trước.
- Phần 6, bỏ phiếu có thể giảm lỗi riêng lẻ nếu các mô hình sai ở các mẫu khác nhau. Phần 7 dùng Test sau khi chốt tham số. Voting đúng 192/240, hơn GNB một mẫu. Một lần chia dữ liệu chưa đủ chứng minh tính ổn định.

## Đối chiếu máy thật

Tệp doi_chieu.csv ghi dự đoán từ hàm infer cho từng cấu hình, đối chiếu với lớp tính từ giá tham khảo. Không dùng kết quả này để chỉnh tham số. Mã 0, 1, 2, 3 tương ứng Giá rẻ, Tầm trung, Cận cao cấp, Cao cấp. Một số CPU vượt mức tối đa 4,03 GHz trong dữ liệu mô phỏng. Phép kiểm tra gọi trực tiếp hàm dự đoán với giá trị gốc.

Kết quả lần lượt đúng 1/5, 2/6, 8/10 và 10/11 theo bốn lớp. Tổng cộng 21/32 (65,63% khi làm tròn thông thường). Cả 11 trường hợp sai đều lệch một phân khúc. Cấu hình không phản ánh đầy đủ thương hiệu, thời điểm và khuyến mãi. Danh mục nhỏ, nhiều phiên bản cùng dòng và chỉ hai hãng nên chưa đại diện thị trường. Cần thu thập thêm giá cùng thời điểm và kiểm tra trên các dòng máy chưa gặp, tách theo dòng máy để tránh các phiên bản quá giống nhau.
