import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#1 Đọc dữ liệu

ddgn = pd.read_csv("data/real_estate.csv")
print("Kich thuoc (Dong, Cot): ", ddgn.shape)

#2 Xóa cột đầu tiên

# ddgn = ddgn.drop(columns = "No")
ddgn = ddgn.drop(columns = ddgn.columns[0])
print("Kich thuoc (Dong, Cot) sau khi xoa: ", ddgn.shape)

#3 Danh sach ten cot va cac dong du lieu
print("Danh sach 20 du lieu dau cua real_estate_csv")
print(ddgn.head(20).to_string(index=False))
print(ddgn.describe().round(2).to_string())

#4 Chia tap train 0.8 va tap test 0.2

ddgn_train, ddgn_test = train_test_split(ddgn, test_size = 0.2,
random_state = 42)

print(f"So mau tap train la {ddgn_train.shape[0]}") # len(train_ddgn)
print(f"so mau tap test la {ddgn_test.shape[0]}") # len(test_ddgn)

#5 Kiem tra du lieu
print("Ton tai so o trong cua moi cot: ")
print(ddgn.isnull().sum()) # gia tri NULL
duplicates = ddgn.duplicated().sum()
print("so dong trung: ", duplicates)
if duplicates > 0:
 ddgn = ddgn.drop_duplicates() # gia tri trung

Q1 = ddgn[ddgn.columns[6]].quantile(0.25) #Tu phan vi 1
Q3 = ddgn["Y house price of unit area"].quantile(0.75) #Tu phan vi 3
KTPV = Q3 - Q1
MinBT = Q1 - 1.5 * KTPV #San gia tri bat thuong nho
MaxBT = Q3 + 1.5 * KTPV #San gia tri bat thuong lon

      #danh sach diembatthuong
BatThuong = ddgn[(ddgn[ddgn.columns[6]] > MaxBT) | (ddgn["Y house price of unit area"] < MinBT)] 

print(f"Co {BatThuong.shape[0]} gia tri bat thuong: ")
print(BatThuong.to_string(index=False))


#Chia bo train va test ra X va y, X train va Y train de huan luyen, X test va Y test de test
X = ddgn.drop(columns = ddgn.columns[6])
y = ddgn["Y house price of unit area"]
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size = 0.8, random_state = 42)

#5 Chuan hang thang do du lieu (0.00 la trung binh)
scaler = StandardScaler()
# Tính và lưu lại giá trị trung bình và độ lệch chuẩn từng cột X_train sau đó quy đổi z = (x-u)/do lech chuan
# Bước fit đi tính trung bình ($\mu$) và độ lệch chuẩn ($\sigma$) 
# của 6 cột trong X_train, rồi ghi thẳng 12 con số này 
# vào 2 ngăn nhớ nội bộ của scaler là scaler.mean_ và scaler.scale_. 
# Lưu xong, bước transform mới dùng chính bộ số vừa lưu để quy đổi X_train.
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns = X.columns)

X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns = X.columns)


X_train_scaled.to_csv("data/X_train_scaled.csv", index = False)
X_test_scaled.to_csv("data/X_test_scaled.csv", index = False)
y_train.to_csv("data/y_train.csv", index = False)
y_test.to_csv("data/y_test.csv", index = False)
