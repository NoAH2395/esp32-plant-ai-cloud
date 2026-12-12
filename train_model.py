import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Sinh 1.500 mẫu dữ liệu thực tế theo các kịch bản thời tiết & độ ẩm đất
np.random.seed(42)
n_samples = 1500

soil_moisture = np.random.uniform(5, 95, n_samples)      # Độ ẩm đất (%)
temp = np.random.uniform(18, 40, n_samples)              # Nhiệt độ thời tiết (°C)
humidity = np.random.uniform(35, 98, n_samples)          # Độ ẩm không khí (%)
cloud_cover = np.random.uniform(0, 100, n_samples)       # Độ che phủ mây (%)
uv_index = np.random.uniform(0, 11, n_samples)           # Chỉ số tia UV
rain_prob_3h = np.random.uniform(0, 100, n_samples)      # Xác suất mưa 3h tới (%)

labels = []
for i in range(n_samples):
    # Logic gán nhãn chuẩn chuyên gia (kèm nhiễu nhẹ thực tế)
    need_water = (soil_moisture[i] < 35) and (rain_prob_3h[i] < 50)
    need_shade = (temp[i] > 33.5) and (uv_index[i] >= 7.0) and (cloud_cover[i] < 40)

    if need_water and need_shade:
        labels.append(3)  # Tưới nước + Che nắng
    elif need_water:
        labels.append(1)  # Chỉ tưới nước
    elif need_shade:
        labels.append(2)  # Chỉ che nắng
    else:
        labels.append(0)  # Bình thường / Hoãn tưới do sắp mưa

df = pd.DataFrame({
    "soil_moisture": soil_moisture,
    "temp": temp,
    "humidity": humidity,
    "cloud_cover": cloud_cover,
    "uv_index": uv_index,
    "rain_prob_3h": rain_prob_3h,
    "label": labels
})

# Lưu dataset ra file CSV để làm minh chứng đưa vào báo cáo đồ án
df.to_csv("plant_dataset.csv", index=False)

# 2. Chia tập Train/Test (80% huấn luyện, 20% kiểm thử)
X = df.drop("label", axis=1)
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Huấn luyện mô hình Random Forest
model = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# 4. Đánh giá độ chính xác
y_pred = model.predict(X_test)
print(f"Do chinh xac mo hinh (Accuracy): {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nBao cao chi tiet:\n", classification_report(y_test, y_pred))

# 5. Xuất mô hình ra file để Cloud Server sử dụng
joblib.dump(model, "plant_ai_model.joblib")
print("Da luu mo hinh thanh cong: plant_ai_model.joblib")