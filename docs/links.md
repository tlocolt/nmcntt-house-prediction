## Project plan


## Week 01
- Báo cáo tuần 01:
  Các yêu cầu `(100% hoàn thành)`:
  1. Môi trường và thư viện `(hoàn thành)`: Cài đặt môi trường Python (Miniconda) cùng các thư viện cần thiết trong `src/requirements.txt` (`pandas`, `scikit-learn`, `joblib`, `streamlit` cùng `numpy`, `matplotlib`).
  2. Đọc và khảo sát dữ liệu `(hoàn thành)`: Nạp tập dữ liệu `data/real_estate.csv` gồm 414 mẫu và 8 cột thông qua hàm `load_raw_data()` (`src/function.py`) và hiển thị toàn bộ bảng dữ liệu bằng `raw.to_string(index=False)` trong `src/load_data.py`.
  3. Tái cấu trúc bảng `(hoàn thành)`: Trong hàm `data_clean()`, loại bỏ cột số thứ tự `No` và chuẩn hóa tên 7 cột còn lại thành `["transaction_date", "house_age", "mrt_distance", "stores_number", "latitude", "longitude", "price"]`.
  4. Phân chia tập dữ liệu `(hoàn thành)`: Tách ma trận đặc trưng đầu vào `FEATURES` (6 thuộc tính) và biến mục tiêu `price`, sau đó chia ngẫu nhiên theo tỷ lệ 80% Train `(331 mẫu ~ 79.95%)` : 20% Test `(83 mẫu ~ 20.05%)` bằng hàm `data_split()` (`random_state=42`).
- Video demo tuần 01: https://youtu.be/6fwRJEIcXnk

## Week 02
- Báo cáo tuần 02:
  Các yêu cầu `(100% hoàn thành)`:
  1. Kiểm tra dữ liệu khuyết thiếu và trùng lặp `(hoàn thành)`: Rà soát toàn bộ tập dữ liệu trong `src/preprocess.py` bằng `raw.isna().sum().sum()` (ghi nhận `0` giá trị NULL) và `raw.drop(columns="No").duplicated().sum()` (ghi nhận `0` dòng trùng lặp).
  2. Phân tích tương quan và kiểm tra bất thường `(hoàn thành)`: Tính ngưỡng `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` cho cột `price` trên tập Train (`331 mẫu`), ghi nhận ngưỡng `[0.7250, 74.1250]` với `3` điểm ngoại lai (`78.3`, `78.0`, `117.5`) để khảo sát (giữ nguyên toàn bộ 331 mẫu Train); đồng thời tính hệ số tương quan Pearson với `price` (`mrt_distance`: `-0.66`, `stores_number`: `0.55`, `latitude`: `0.53`) và vẽ biểu đồ phân tán `outputs/mrt_vs_price.png`.
  3. Chuẩn hóa dữ liệu `(hoàn thành)`: Áp dụng chuẩn hóa Z-score `StandardScaler()` (`fit_transform` trên `X_train` và `transform` trên `X_test`) cho toàn bộ 6 đặc trưng đầu vào nhằm đưa các biến về cùng thang đo (trung bình `0`, độ lệch chuẩn `1`).
  4. Xuất dữ liệu đã tiền xử lý `(hoàn thành)`: Lưu kết quả sau chuẩn hóa ra hai tệp `outputs/train_processed.csv` (`331 mẫu`) và `outputs/test_processed.csv` (`83 mẫu`).
- Video demo tuần 02: https://www.youtube.com/watch?v=vYSkrZWhoAA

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
