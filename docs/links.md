## Project plan


## Week 01
- Báo cáo tuần 01: 
  Các yêu cầu `(100% hoàn thành)`:
    1. Môi trường và thư viện `(hoàn thành)`: Cài đặt môi trường Python (Miniconda) cùng các thư viện `pandas, numpy và scikit-learn`.
    2. Đọc và khảo sát dữ liệu `(hoàn thành)`: Nạp tập dữ liệu `real_estate.csv` gồm 414 mẫu và 8 cột bằng `pandas.read_csv()`, kiểm tra toàn bộ bảng dữ liệu `(to_string())` và các chỉ số thống kê mô tả `(describe())`.
    3. Tái cấu trúc bảng `(hoàn thành)`: Loại bỏ cột số thứ tự `No` và chuẩn hóa tên 7 cột còn lại thành `["date", "age", "mrt", "num", "lat", "long", "price"]`.
    4. Phân chia tập dữ liệu `(hoàn thành)`: Tách ma trận đặc trưng đầu vào X (6 thuộc tính) và biến mục tiêu Y (price), sau đó chia ngẫu nhiên theo tỷ lệ 80% Train `(331 mẫu ~ 79.95%)` : 20% Test `(83 mẫu ~ 20.05%)`
- Video demo tuần 01:

## Week 02
- Báo cáo tuần 02:
  Các yêu cầu `(100% hoàn thành)`:
    1. Kiểm tra dữ liệu khuyết thiếu `(hoàn thành)`: Rà soát toàn bộ tập dữ liệu bằng `data.isnull().sum()` (Ghi nhận 0 giá trị NULL)
    2. Tìm số ngoại lai - các dữ liệu bất thường `(hoàn thành)`: Tính ngưỡng `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` riêng trên tập Train (331 mẫu) (Ghi nhận số ngoại lai: mrt (28 mẫu), long (28 mẫu), lat (7 mẫu), price (3 mẫu))
    3. Lọc dữ liệu `(hoàn thành)`: Loại bỏ 3 mẫu price vượt trên `74.1250`, thu được tập huấn luyện sạch X_clean, Y_clean gồm `328 mẫu ~ 99.09%` tập Train ban đầu
    4. Điều chỉnh phân phối dữ liệu `(hoàn thành)`: Áp dụng hàm logarit `np.log1p()` cho cột khoảng cách tới trạm tàu điện `mrt` trên cả hai tập Train và Test nhằm giảm độ lệch phải của dữ liệu.
- Video demo tuần 02:

## Week 03
- Báo cáo tuần 03:
- Video demo tuần 03:

## Week 04
- Báo cáo tuần 04:
- Video demo tuần 04:

## Week 05
- Báo cáo tuần 05:
- Video demo tuần 05:

## Tổng kết
- Báo cáo tổng kết:
- Hướng dẫn sử dụng:
- Video demo:
