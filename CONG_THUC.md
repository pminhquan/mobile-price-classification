# Cơ sở lý thuyết và ví dụ tính toán

## Buổi 2 • Tiền xử lý

1. Thiếu nhãn thì loại khỏi bảng chung. Chỉ điền sạc 0 W nếu cờ nguồn xác nhận không hỗ trợ. Với thông số số học còn trống, dùng trung vị Train.
2. Bỏ dòng trùng hoàn toàn. Những máy có cùng cấu hình nhưng khác tên được đưa vào cùng một tập. Chia tập trước khi học trung vị, ngưỡng lớp, IQR và thang đo.
3. IQR = Q3 − Q1. Gắn cờ khi x < Q1 − 1,5 IQR hoặc x > Q3 + 1,5 IQR. Giá Train có Q1 = 13.774 và Q3 = 32.990, nên ngưỡng trên là 61.814 INR. Có 46 giá trên ngưỡng. Giữ lại vì giá cao chưa chứng minh sai. Nếu IQR bằng 0, các giá trị khác trung vị dễ bị gắn cờ.
4. Hai cờ 5G, NFC chuyển thành 0/1. One-hot tạo 37 cột hãng từ Train. Cộng 13 cột số và cờ được 50 cột.
5. KNN dùng z = (x − min Train)/(max Train − min Train). Nếu mẫu số bằng 0, thay mẫu số bằng 1. Giá trị mới có thể ngoài [0,1]. Cây giữ đơn vị gốc.

**Tạo nhãn** Tính F(t) = số điểm Train ≤ t chia tổng số mẫu Train. Chọn hai điểm có F(t) gần 1/3 và 2/3 nhất. Lớp 0 đến 75, lớp 1 từ 76 đến 82, lớp 2 từ 83. Số mẫu Train lần lượt 171, 168, 186. Tỷ lệ lớp lớn nhất trên nhỏ nhất là 1,11 nên giữ nguyên phân bố.

## Ví dụ chung cho bốn mô hình

Chạy `python vi_du.py`. Bốn mẫu giả định dùng để tính tay. Giá tính bằng nghìn INR. Cây minh họa sâu 1, lá tối thiểu 1 mẫu. KNN minh họa K = 3. Cấu hình chính thức được chọn riêng trên Validation.

| Mẫu | RAM (GB) | Pin (mAh) | Bộ nhớ (GB) | CPU (GHz) | Giá | Lớp |
|---|---:|---:|---:|---:|---:|---:|
| M1 | 2 | 4000 | 64 | 2,4 | 10 | 0 |
| M2 | 4 | 5500 | 128 | 2,0 | 12 | 0 |
| M3 | 8 | 4500 | 512 | 2,8 | 24 | 1 |
| M4 | 10 | 6000 | 256 | 3,2 | 26 | 2 |
| q | 5,5 | 5000 | 128 | 2,6 | ? | ? |

## Buổi 11 • KNN

1. Min–Max từng cột theo M1–M4. Mẫu q trở thành (0,4375, 0,5, 1/7, 0,5).
2. Euclidean = √Σ(xⱼ − uⱼ)². Manhattan = Σ|xⱼ − uⱼ|. Với M2, bốn chênh lệch tuyệt đối là 0,1875 và 0,25 và 0 và 0,5. Tổng bằng 0,9375. Căn tổng bình phương bằng 0,589624.
3. Sắp tăng theo từng độ đo, lấy ba mẫu gần nhất.

| Độ đo | M1 | M2 | M3 | M4 | Thứ tự chọn |
|---|---:|---:|---:|---:|---|
| Euclidean | 0,699709 | 0,589624 | 0,960535 | 0,947649 | M2, M1, M4 |
| Manhattan | 1,247024 | 0,937500 | 1,586310 | 1,848214 | M2, M1, M3 |

4. Phân loại Euclidean có phiếu 0, 0, 2 nên chọn lớp 0. Hồi quy Manhattan lấy (12 + 10 + 24)/3 ≈ 15,333 nghìn INR. Đổi độ đo cho hồi quy sang Euclidean cho (12 + 10 + 26)/3 = 16. Khi hòa phiếu, chọn lớp hòa có láng giềng gần nhất.
5. Thử K thuộc {1, 3, 5, 7, 11, 15, 23}. Với seed 42, Validation chọn K = 1 Manhattan cho giá và K = 1 Euclidean cho phân loại.

## Chọn cột khi xây cây

Có 12 ngưỡng, mỗi cột 3 ngưỡng. Xem `results/vi_du_cay.csv`. RAM ≤ 6, bộ nhớ ≤ 192 và CPU ≤ 2,6 chia cùng nhóm M1–M2 và M3–M4. Cả ba đạt Gini Gain 0,375 và mức giảm MSE 49. Hàm fit_tree chỉ cập nhật khi lợi ích lớn hơn nên giữ cột RAM xét đầu tiên. Các phép tính bên dưới minh họa riêng cột RAM.

## Buổi 12 • Cây phân loại

1. Với pᵢ = số mẫu lớp i / n, Entropy = −Σ pᵢ log₂ pᵢ, bỏ qua pᵢ = 0. Gini = 1 − Σ pᵢ². Gốc có tỷ lệ 1/2, 1/4, 1/4 nên Entropy = 1,5 và Gini = 0,625.
2. Ngưỡng t = (a+b)/2 giữa hai giá trị phân biệt liên tiếp. Trái ≤ t và phải > t. Gain = I(gốc) − nL/n × I(trái) − nR/n × I(phải). Dùng Entropy cho Information Gain và Gini cho Gini Gain.
3. Gini Gain tại 3, 6, 9 lần lượt là 0,125, 0,375 và 0,29167. Chọn 6. Tại đây Information Gain = 1. Dự án dùng Gini Gain để phân nhánh, lưu cả hai chỉ số gốc trong results/gain_goc.csv.
4. Mẫu 5,5 đi trái và nhận lớp 0. Cây thật lặp lại đến giới hạn sâu, nút thuần, không đủ mẫu hoặc không giảm thêm. Tại lá, nếu hai lớp bằng phiếu chọn mã nhỏ hơn.

## Buổi 12 • Cây hồi quy

1. Trung bình giá = (10+12+24+26)/4 = 18.
2. MSE = Σ(yᵢ − trung bình)²/n = (64+36+36+64)/4 = 50.
3. MSE sau chia = nL/n × MSE trái + nR/n × MSE phải. Tại ngưỡng 6 hai bên đều có MSE bằng 1.
4. Mức giảm = MSE cha − MSE sau chia. Tại 3, 6, 9 lần lượt là 21,333, 49 và 21,333. Chọn 6 nên mẫu 5,5 đi trái, dự đoán (10+12)/2 = 11 nghìn INR.

Khi huấn luyện, biểu thức tương đương là nL nR / n² × (trung bình trái − trung bình phải)². Hàm bang_gain đối chiếu hai cách tính ở từng ngưỡng gốc. Trên dữ liệu thật, cây giá chia đầu tiên theo resolution_height ≤ 2470 px, cây phân loại theo RAM ≤ 5 GB.

## Đánh giá

- Với e = y − ŷ, MAE = Σ|e|/n, RMSE = √(Σe²/n), R² = 1 − Σe² / Σ(y − trung bình y)².
- Accuracy = số dự đoán đúng / tổng mẫu. Theo từng lớp, P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R). Mẫu số bằng 0 cho điểm 0. Macro-F1 là trung bình F1 ba lớp.
- Chênh lệch học quá khớp được theo dõi bằng MAE Validation − MAE Train hoặc F1 Train − F1 Validation. Chênh lệch dương lớn cần kiểm tra thêm.

## Thực nghiệm bổ sung

- Baseline dùng trung vị giá và lớp phổ biến nhất trên Train, giữ cố định trên Test.
- DT-log học z = ln(1 + giá), hoàn nguyên bằng exp(z dự đoán) − 1. So sánh 16 cấu hình theo MAE Validation tính bằng INR.
- Bias theo nhóm giá bằng trung bình của dự đoán trừ giá thật. Mốc phân nhóm lấy từ Train.
