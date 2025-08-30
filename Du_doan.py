import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Đọc dữ liệu
train_df = pd.read_csv("D:\\age_train.csv") 
test_df = pd.read_csv("D:\\age_test.csv")

# Tách cột "Blood Pressure (s/d)" thành hai cột riêng
train_df[['Systolic_BP', 'Diastolic_BP']] = train_df['Blood Pressure (s/d)'].str.split('/', expand=True)
test_df[['Systolic_BP', 'Diastolic_BP']] = test_df['Blood Pressure (s/d)'].str.split('/', expand=True)

# Chuyển đổi các cột mới sang kiểu số
train_df['Systolic_BP'] = pd.to_numeric(train_df['Systolic_BP'])
train_df['Diastolic_BP'] = pd.to_numeric(train_df['Diastolic_BP'])
test_df['Systolic_BP'] = pd.to_numeric(test_df['Systolic_BP'])
test_df['Diastolic_BP'] = pd.to_numeric(test_df['Diastolic_BP'])

# Loại bỏ cột gốc "Blood Pressure (s/d)"
train_df.drop(columns=['Blood Pressure (s/d)'], inplace=True)
test_df.drop(columns=['Blood Pressure (s/d)'], inplace=True)

# Điền giá trị thiếu cho các cột số bằng giá trị trung vị
num_features = test_df.select_dtypes(include=[np.number])
for column in num_features:
    train_df[column].fillna(train_df[column].median(), inplace=True)
    test_df[column].fillna(test_df[column].median(), inplace=True)

# Danh sách các cột với giá trị thiếu là dạng phân loại
cat_missing_values = ['Education Level', 'Alcohol Consumption', 'Chronic Diseases', 'Medication Use', 'Family History']

# Điền giá trị thiếu cho các cột phân loại bằng giá trị xuất hiện nhiều nhất
for column in cat_missing_values:
    most_frequent = train_df[column].mode()[0]
    train_df[column].fillna(most_frequent, inplace=True)
    test_df[column].fillna(most_frequent, inplace=True)

# Loại bỏ các cột phân loại này nếu không cần thiết
train_df.drop(columns=cat_missing_values, inplace=True)
test_df.drop(columns=cat_missing_values, inplace=True)

# Mã hóa các cột phân loại
label_encoder = LabelEncoder()
categorical_features = ['Gender', 'Smoking Status', 'Sleep Patterns',
                        'Diet','Physical Activity Level','Income Level',
                        'Mental Health Status']

for feature in categorical_features:
    train_df[feature] = label_encoder.fit_transform(train_df[feature])
    test_df[feature] = label_encoder.transform(test_df[feature])

# Xác định biến đầu vào và biến mục tiêu
X = train_df.drop(columns=['Age (years)'])
y = train_df['Age (years)']

# Chia dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Chuẩn hóa dữ liệu bằng MinMaxScaler
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Sử dụng RandomForestRegressor để dự đoán tuổi
model = RandomForestRegressor(random_state=42, n_estimators=100)
model.fit(X_train_scaled, y_train)

# Dự đoán
y_pred = model.predict(X_val_scaled)

# Tạo DataFrame so sánh giữa tuổi thực tế và dự đoán
comparison_df = pd.DataFrame({
    'Actual Age': y_val,
    'Predicted Age': y_pred
})

# Hiển thị bảng so sánh
print(comparison_df.head(10))  # In ra 10 dòng đầu tiên của bảng so sánh

# Tính toán Mean Squared Error
mse = mean_squared_error(y_val, y_pred)
print(f'Validation Mean Squared Error: {mse}')
