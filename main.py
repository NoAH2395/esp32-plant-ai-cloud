import time
import urllib.parse
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="ESP32 Smart Plant AI Cloud (Blynk Edition)")

LATITUDE = 16.0025
LONGITUDE = 108.2630
BLYNK_TOKEN = "L6K4RdUibCQg_ssnEuHJ2r0AhT6fWIKt"

last_alert_time = 0
last_alert_label = 0

def load_or_train_model():
    try:
        loaded = joblib.load("plant_ai_model.joblib")
        loaded.predict(np.array([[50.0, 28.0, 70.0, 20.0, 5.0, 10.0]]))
        return loaded
    except Exception as e:
        print("Tu dong huan luyen lai mo hinh cho phu hop moi truong Cloud:", e)
        np.random.seed(42)
        n = 1500
        soil = np.random.uniform(5, 95, n)
        temp = np.random.uniform(18, 40, n)
        hum = np.random.uniform(35, 98, n)
        cloud = np.random.uniform(0, 100, n)
        uv = np.random.uniform(0, 11, n)
        rain = np.random.uniform(0, 100, n)

        labels = []
        for i in range(n):
            need_w = (soil[i] < 35) and (rain[i] < 50)
            need_s = (temp[i] > 33.5) and (uv[i] >= 7.0) and (cloud[i] < 40)
            if need_w and need_s:
                labels.append(3)
            elif need_w:
                labels.append(1)
            elif need_s:
                labels.append(2)
            else:
                labels.append(0)

        X = np.column_stack([soil, temp, hum, cloud, uv, rain])
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42)
        clf.fit(X, labels)
        joblib.dump(clf, "plant_ai_model.joblib")
        return clf

model = load_or_train_model()

class SensorPayload(BaseModel):
    device_id: str
    soil_moisture: float

@app.get("/")
def health_check():
    return {"status": "online", "service": "ESP32 Smart Plant AI Cloud (Blynk)"}

def get_weather_by_location(lat: float, lon: float):
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,cloud_cover"
            f"&hourly=uv_index,precipitation_probability"
            f"&timezone=Asia%2FHo_Chi_Minh&forecast_days=2"
        )
        res = requests.get(url, timeout=8).json()
        current = res["current"]
        hourly = res["hourly"]

        # Lấy đúng giờ hiện tại ở Việt Nam (UTC+7)
        vn_now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
        current_hour_str = vn_now.strftime("%Y-%m-%dT%H:00")
        idx = hourly["time"].index(current_hour_str)

        # Lấy mức cao nhất trong 3 giờ tới (từ idx đến idx + 3)
        max_uv_3h = max(hourly["uv_index"][idx : idx + 3])
        max_rain_3h = max(hourly["precipitation_probability"][idx : idx + 3])

        return {
            "temp": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "cloud_cover": current["cloud_cover"],
            "uv_index": max_uv_3h,
            "rain_prob_3h": max_rain_3h,
        }
    except Exception as e:
        print("Loi lay thoi tiet, dung du lieu du phong:", e)
        return {
            "temp": 29.0,
            "humidity": 70,
            "cloud_cover": 25,
            "uv_index": 5.5,
            "rain_prob_3h": 15
        }

def sync_to_blynk(soil_moisture: float, temp: float, humidity: int, uv_index: float, rain_prob: int, status_text: str, alert_msg: str, should_notify: bool):
    try:
        encoded_status = urllib.parse.quote(status_text)
        update_url = (
            f"https://blynk.cloud/external/api/batch/update?token={BLYNK_TOKEN}"
            f"&V0={soil_moisture}&V1={temp}&V2={encoded_status}&V3={uv_index}&V4={rain_prob}"
        )
        requests.get(update_url, timeout=10)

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
    try:
        weather = get_weather_by_location(LATITUDE, LONGITUDE)
        features = np.array([[
            data.soil_moisture,
            weather["temp"],
            weather["humidity"],
            weather["cloud_cover"],
            weather["uv_index"],
            weather["rain_prob_3h"]
        ]])

        label = int(model.predict(features)[0])
        confidence = float(np.max(model.predict_proba(features)))

        status_vn_map = {0: "Ổn định", 1: "Cần tưới nước", 2: "Cần che nắng", 3: "Cần tưới & che nắng"}
        action_code_map = {0: "ON_DINH", 1: "CAN_TUOI_NUOC", 2: "CAN_CHE_NANG", 3: "CAN_TUOI_VA_CHE_NANG"}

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
            last_alert_time = 0

        notified = sync_to_blynk(
            soil_moisture=data.soil_moisture,
            temp=weather["temp"],
            humidity=weather["humidity"],
            uv_index=weather["uv_index"],
            rain_prob=weather["rain_prob_3h"],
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
    except Exception as e:
        return {"error": str(e)}
