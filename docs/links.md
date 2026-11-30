## Project plan


## Week 01
- Báo cáo tuần 01:
  Các yêu cầu `(100% hoàn thành)`:
  1. Môi trường và thư viện `(hoàn thành)`: Cài đặt môi trường Python (Miniconda) cùng hai thư viện là `pandas` và `scikit-learn`.
  2. Đọc và khảo sát dữ liệu `(hoàn thành)`: Nạp tập dữ liệu `data/real_estate.csv` gồm 414 mẫu và 8 cột thông qua hàm `load_raw_data()` (`src/function.py`) và hiển thị toàn bộ bảng dữ liệu bằng `raw.to_string(index=False)` trong `src/load_data.py`.
  3. Tái cấu trúc bảng `(hoàn thành)`: Trong hàm `data_clean()`, loại bỏ cột số thứ tự `No` và chuẩn hóa tên 7 cột còn lại thành `["transaction_date", "house_age", "mrt_distance", "stores_number", "latitude", "longitude", "price"]`.
  4. Phân chia tập dữ liệu `(hoàn thành)`: Tách ma trận đặc trưng đầu vào `FEATURES` (6 thuộc tính) và biến mục tiêu `price`, sau đó chia ngẫu nhiên theo tỷ lệ 80% Train `(331 mẫu ~ 79.95%)` : 20% Test `(83 mẫu ~ 20.05%)` bằng hàm `data_split()`.
- Video demo tuần 01: https://youtu.be/6fwRJEIcXnk

## Week 02
- Báo cáo tuần 02:
  Các yêu cầu `(100% hoàn thành)`:
  1. Bổ sung thư viện trực quan hóa `(hoàn thành)`: Cài đặt thêm thư viện `matplotlib` để phục vụ vẽ biểu đồ khảo sát dữ liệu trong `src/preprocess.py`.
  2. Kiểm tra dữ liệu khuyết thiếu và trùng lặp `(hoàn thành)`: Rà soát toàn bộ tập dữ liệu bằng `raw.isna().sum().sum()` (ghi nhận `0` giá trị NULL) và `raw.drop(columns="No").duplicated().sum()` (ghi nhận `0` dòng trùng lặp).
  3. Phân tích tương quan và kiểm tra bất thường `(hoàn thành)`: Tính ngưỡng `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` cho cột `price` trên tập Train (`331 mẫu`), ghi nhận ngưỡng `[0.7250, 74.1250]` với `3` điểm ngoại lai (`78.3`, `78.0`, `117.5`) để khảo sát (giữ nguyên 331 mẫu Train); đồng thời tính tương quan Pearson với `price` (`mrt_distance`: `-0.66`, `stores_number`: `0.55`, `latitude`: `0.53`) và xuất biểu đồ phân tán `outputs/mrt_vs_price.png`.
  4. Chuẩn hóa và xuất dữ liệu `(hoàn thành)`: Áp dụng chuẩn hóa Z-score `StandardScaler()` (`fit_transform` trên `X_train`, `transform` trên `X_test`) cho 6 đặc trưng đầu vào và lưu kết quả ra `outputs/train_processed.csv` (`331 mẫu`), `outputs/test_processed.csv` (`83 mẫu`).
- Video demo tuần 02: https://www.youtube.com/watch?v=vYSkrZWhoAA

## Week 03
- Báo cáo tuần 03:
  Các yêu cầu `(100% hoàn thành)`:
  1. Bổ sung thư viện lưu trữ mô hình `(hoàn thành)`: Cài đặt thêm thư viện `joblib` để đóng gói mô hình sau khi huấn luyện trong `src/train.py`.
  2. Xây dựng Pipeline huấn luyện `(hoàn thành)`: Đóng gói bước chuẩn hóa `StandardScaler()` (từ hàm `build()` trong `preprocess.py`) cùng mô hình hồi quy vào `sklearn.pipeline.Pipeline` nhằm tránh rò rỉ dữ liệu (data leakage).
  3. Đánh giá chéo 5-Fold Cross-Validation `(hoàn thành)`: Chia tập Train (`331 mẫu`) thành 5 phần bằng `KFold(n_splits=5, shuffle=True, random_state=42)` để đối chiếu mô hình cơ sở `DummyRegressor(strategy="mean")` (`MAE = 10.7036`, `RMSE = 13.6420`, `R2 = -0.0255`) với `LinearRegression()` (`MAE = 6.5453`, `RMSE = 9.1109`, `R2 = 0.5478`).
  4. Huấn luyện và đóng gói mô hình `(hoàn thành)`: Huấn luyện `LinearRegression` trên toàn bộ `331 mẫu` Train, xuất kết quả ra `outputs/week3_csv_result.csv`, `outputs/week3_coefficient.csv` và lưu mô hình kèm biên giá trị (`ranges`), trung vị (`medians`) vào `model/model.joblib`.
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
