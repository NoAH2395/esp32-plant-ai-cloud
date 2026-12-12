import time
import urllib.parse
import requests
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ESP32 Smart Plant AI Cloud (Blynk Edition)")

# Nạp mô hình AI đã huấn luyện
model = joblib.load("plant_ai_model.joblib")

# Tọa độ vị trí đặt cây (Ngũ Hành Sơn, Đà Nẵng)
LATITUDE = 16.0025
LONGITUDE = 108.2630

# Token thiết bị Blynk IoT của bạn
BLYNK_TOKEN = "L6K4RdUibCQg_ssnEuHJ2r0AhT6fWIKt"

# Bộ nhớ chống spam thông báo (Cooldown 60 phút = 3600 giây)
last_alert_time = 0
last_alert_label = 0

class SensorPayload(BaseModel):
    device_id: str
    soil_moisture: float  # Giá trị % độ ẩm đất gửi từ ESP32

@app.get("/")
def health_check():
    return {"status": "online", "service": "ESP32 Smart Plant AI Cloud (Blynk)"}

def get_weather_by_location(lat: float, lon: float):
    """Lấy dữ liệu thời tiết hiện tại & dự báo mưa từ Open-Meteo API"""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,cloud_cover,uv_index"
        "&hourly=precipitation_probability&forecast_days=1&timezone=auto"
    )
    res = requests.get(url, timeout=10).json()
    current = res["current"]
    rain_probs = res["hourly"]["precipitation_probability"][:3]
    max_rain_prob = max(rain_probs) if rain_probs else 0

    return {
        "temp": current["temperature_2m"],
        "humidity": current["relative_humidity_2m"],
        "cloud_cover": current["cloud_cover"],
        "uv_index": current["uv_index"],
        "rain_prob_3h": max_rain_prob
    }

def sync_to_blynk(soil_moisture: float, temp: float, status_text: str, alert_msg: str, should_notify: bool):
    """Cập nhật thông số lên V0, V1, V2 và đẩy thông báo qua Event plant_alert"""
    try:
        # 1. Cập nhật đồng thời 3 chân ảo lên Dashboard Blynk
        encoded_status = urllib.parse.quote(status_text)
        update_url = (
            f"https://blynk.cloud/external/api/batch/update?token={BLYNK_TOKEN}"
            f"&V0={soil_moisture}&V1={temp}&V2={encoded_status}"
        )
        requests.get(update_url, timeout=10)

        # 2. Gửi Push Notification nếu AI phát hiện cần chăm sóc
        if should_notify:
            encoded_msg = urllib.parse.quote(alert_msg)
            event_url = (
                f"https://blynk.cloud/external/api/logEvent?token={BLYNK_TOKEN}"
                f"&code=plant_alert&description={encoded_msg}"
            )
            res = requests.get(event_url, timeout=10)
            return res.status_code == 200
        return False
    except Exception as e:
        print("Loi ket noi Blynk:", e)
        return False

@app.post("/api/v1/predict")
def predict_plant_status(data: SensorPayload):
    global last_alert_time, last_alert_label

    # 1. Lấy thời tiết theo tọa độ
    weather = get_weather_by_location(LATITUDE, LONGITUDE)

    # 2. Tạo vector đầu vào cho mô hình AI
    features = np.array([[
        data.soil_moisture,
        weather["temp"],
        weather["humidity"],
        weather["cloud_cover"],
        weather["uv_index"],
        weather["rain_prob_3h"]
    ]])

    # 3. Suy luận trạng thái
    label = int(model.predict(features)[0])
    confidence = float(np.max(model.predict_proba(features)))

    status_vn_map = {
        0: "Ổn định",
        1: "Cần tưới nước",
        2: "Cần che nắng",
        3: "Cần tưới & che nắng"
    }

    action_code_map = {
        0: "ON_DINH",
        1: "CAN_TUOI_NUOC",
        2: "CAN_CHE_NANG",
        3: "CAN_TUOI_VA_CHE_NANG"
    }

    # 4. Kiểm tra điều kiện chống spam (60 phút)
    now = time.time()
    should_notify = False
    alert_description = ""

    if label != 0:
        if (now - last_alert_time > 3600) or (label > last_alert_label):
            should_notify = True
            alert_description = (
                f"{status_vn_map[label]}! Độ ẩm đất: {data.soil_moisture}%, "
                f"Nhiệt độ: {weather['temp']}°C, UV: {weather['uv_index']}, "
                f"Khả năng mưa: {weather['rain_prob_3h']}%."
            )
            last_alert_time = now
            last_alert_label = label
    else:
        last_alert_label = 0

    # 5. Đẩy dữ liệu & cảnh báo sang Blynk App
    notified = sync_to_blynk(
        soil_moisture=data.soil_moisture,
        temp=weather["temp"],
        status_text=f"{status_vn_map[label]} ({confidence*100:.0f}%)",
        alert_msg=alert_description,
        should_notify=should_notify
    )

    return {
        "device_id": data.device_id,
        "soil_moisture": data.soil_moisture,
        "weather_context": weather,
        "ai_prediction": {
            "label": label,
            "action": action_code_map[label],
            "confidence": round(confidence, 3)
        },
        "notification_sent": notified
    }
