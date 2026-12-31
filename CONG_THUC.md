# Công thức và ví dụ vấn đáp

## Buổi 2 • Tiền xử lý

1. Thiếu nhãn thì loại khỏi bảng chung. Chỉ điền sạc 0 W nếu cờ nguồn xác nhận không hỗ trợ. Với thông số số học còn trống, dùng trung vị Train.
2. Bỏ dòng trùng hoàn toàn. Những máy có cùng cấu hình nhưng khác tên được đưa vào cùng một tập. Chia tập trước khi học trung vị, ngưỡng lớp, IQR và thang đo.
3. IQR = Q3 − Q1. Gắn cờ khi x < Q1 − 1,5 IQR hoặc x > Q3 + 1,5 IQR. Giá Train có Q1 = 13.774 và Q3 = 32.990, nên ngưỡng trên là 61.814 INR. Có 46 giá trên ngưỡng. Giữ lại vì giá cao chưa chứng minh sai. Nếu IQR bằng 0, các giá trị khác trung vị dễ bị gắn cờ.
4. Hai cờ 5G, NFC chuyển thành 0/1. One-hot tạo 37 cột hãng từ Train. Cộng 13 cột số và cờ được 50 cột.
5. KNN dùng z = (x − min Train)/(max Train − min Train). Nếu mẫu số bằng 0, thay mẫu số bằng 1. Giá trị mới có thể ngoài [0,1]. Cây giữ đơn vị gốc.

**Tạo nhãn** Tính F(t) = số điểm Train ≤ t chia tổng số mẫu Train. Chọn hai điểm có F(t) gần 1/3 và 2/3 nhất. Lớp 0 đến 75, lớp 1 từ 76 đến 82, lớp 2 từ 83. Số mẫu Train lần lượt 171, 168, 186. Tỷ lệ lớp lớn nhất trên nhỏ nhất là 1,11 nên giữ nguyên phân bố.

## Ví dụ chung cho bốn mô hình

Chạy vi_du.py. Bảng nhỏ minh họa, giá tính bằng nghìn INR. Mẫu cần dự đoán có RAM 5,5 GB.

| RAM | Giá | Lớp |
|---:|---:|---:|
|2|10|0|
|4|12|0|
|8|24|1|
|10|26|2|

## Buổi 11 • KNN

1. Lưu Train đã chuẩn hóa và thử K. Ví dụ chọn K = 3. RAM sau Min–Max là 0, 0,25, 0,75 và 1. Mẫu mới bằng 0,4375.
2. Euclidean = √Σ(xⱼ − uⱼ)². Manhattan = Σ|xⱼ − uⱼ|. Với một thuộc tính cả hai cho 0,4375, 0,1875, 0,3125 và 0,5625.
3. Chọn ba khoảng cách nhỏ nhất, tương ứng 4, 8 và 2 GB.
4. Phân loại đếm phiếu 0, 1, 0 nên chọn lớp 0. Nếu hòa ưu tiên lớp hòa có láng giềng gần nhất. Hồi quy lấy (12 + 24 + 10)/3 ≈ 15,333 nghìn INR.
5. Trên dữ liệu thật, thử các K lẻ từ 1 đến 23, gần √525. Accuracy theo buổi 11 và F1-macro của dự án đều chọn K = 1 Euclidean cho phân loại. K lẻ vẫn có thể hòa khi có ba lớp. Hồi quy chọn theo MAE nhỏ nhất.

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
