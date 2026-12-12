import time
import requests
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ESP32 Smart Plant AI Cloud")

# Nạp mô hình AI đã huấn luyện
model = joblib.load("plant_ai_model.joblib")

# Tọa độ vị trí đặt cây (Ví dụ: Ngũ Hành Sơn, Đà Nẵng - bạn có thể đổi theo tọa độ của bạn)
LATITUDE = 16.0025
LONGITUDE = 108.2630

# Cấu hình Telegram Bot (Điền token và chat_id của bạn nếu muốn nhận thông báo ngay)
TELEGRAM_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"

# Bộ nhớ chống spam thông báo (Cooldown 60 phút = 3600 giây)
last_alert_time = 0
last_alert_label = 0

class SensorPayload(BaseModel):
    device_id: str
    soil_moisture: float  # Giá trị % độ ẩm đất gửi từ ESP32

def get_weather_by_location(lat: float, lon: float):
    """Lấy dữ liệu thời tiết hiện tại & dự báo mưa từ Open-Meteo API"""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,cloud_cover,uv_index"
        "&hourly=precipitation_probability&forecast_days=1&timezone=auto"
    )
    res = requests.get(url, timeout=10).json()
    current = res["current"]
    # Lấy xác suất mưa cao nhất trong 3 giờ tới
    rain_probs = res["hourly"]["precipitation_probability"][:3]
    max_rain_prob = max(rain_probs) if rain_probs else 0

    return {
        "temp": current["temperature_2m"],
        "humidity": current["relative_humidity_2m"],
        "cloud_cover": current["cloud_cover"],
        "uv_index": current["uv_index"],
        "rain_prob_3h": max_rain_prob
    }

def send_telegram_alert(message: str):
    if TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"}
    requests.post(url, json=payload, timeout=10)
    return True

@app.get("/")
def health_check():
    return {"status": "online", "service": "ESP32 Smart Plant AI Cloud"}

@app.post("/api/v1/predict")
def predict_plant_status(data: SensorPayload):
    global last_alert_time, last_alert_label

    # 1. Lấy thời tiết theo vị trí
    weather = get_weather_by_location(LATITUDE, LONGITUDE)

    # 2. Tạo vector đầu vào đúng thứ tự lúc train
    features = np.array([[
        data.soil_moisture,
        weather["temp"],
        weather["humidity"],
        weather["cloud_cover"],
        weather["uv_index"],
        weather["rain_prob_3h"]
    ]])

    # 3. AI dự đoán nhãn & độ tin cậy
    label = int(model.predict(features)[0])
    confidence = float(np.max(model.predict_proba(features)))

    action_map = {
        0: "ON_DINH",
        1: "CAN_TUOI_NUOC",
        2: "CAN_CHE_NANG",
        3: "CAN_TUOI_VA_CHE_NANG"
    }

    # 4. Kiểm tra điều kiện gửi thông báo (chống spam 60 phút, trừ khi mức độ tăng lên)
    now = time.time()
    notified = False
    if label != 0:
        if (now - last_alert_time > 3600) or (label > last_alert_label):
            msg = (
                f"🌱 *NHẮC NHỞ CHĂM SÓC CÂY (AI: {confidence*100:.1f}%)*\n"
                f"• *Trạng thái:* {action_map[label]}\n"
                f"• *Độ ẩm đất:* {data.soil_moisture}%\n"
                f"• *Thời tiết:* {weather['temp']}°C | UV: {weather['uv_index']} | Mây: {weather['cloud_cover']}%\n"
                f"• *Khả năng mưa 3h tới:* {weather['rain_prob_3h']}%"
            )
            notified = send_telegram_alert(msg)
            last_alert_time = now
            last_alert_label = label
    else:
        last_alert_label = 0

    return {
        "device_id": data.device_id,
        "soil_moisture": data.soil_moisture,
        "weather_context": weather,
        "ai_prediction": {
            "label": label,
            "action": action_map[label],
            "confidence": round(confidence, 3)
        },
        "notification_sent": notified
    }