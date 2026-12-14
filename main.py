import time
import urllib.parse
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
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

@app.get("/dashboard", response_class=HTMLResponse)
def mobile_dashboard():
    return """
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Giám Sát Cây AI</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #14171a; color: #f1f5f9; padding: 16px; display: flex; justify-content: center; align-items: flex-start; min-height: 100vh; }
  .card { width: 100%; max-width: 480px; background: linear-gradient(145deg, #1e242b, #171b20); border: 1px solid #2d3640; border-radius: 20px; padding: 18px; box-shadow: 0 10px 30px rgba(0,0,0,0.4); }
  .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
  .title { font-size: 16px; font-weight: 700; color: #e2e8f0; }
  .live-badge { font-size: 12px; padding: 4px 10px; border-radius: 99px; background: rgba(34,197,94,0.15); color: #4ade80; display: flex; align-items: center; gap: 6px; }
  .dot { width: 8px; height: 8px; background: #4ade80; border-radius: 50%; animation: pulse 1.5s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .ai-banner { padding: 16px; border-radius: 14px; margin-bottom: 16px; background: rgba(34,197,94,0.14); border: 1px solid rgba(34,197,94,0.35); transition: 0.3s; }
  .ai-banner.water { background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.4); }
  .ai-banner.sun { background: rgba(251,146,60,0.16); border-color: rgba(251,146,60,0.45); }
  .ai-banner.danger { background: rgba(248,113,113,0.16); border-color: rgba(248,113,113,0.45); }
  .ai-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: #94a3b8; margin-bottom: 5px; }
  .ai-value { font-size: 20px; font-weight: 700; color: #ffffff; }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
  .metric { background: #222932; border: 1px solid #2e3742; border-radius: 14px; padding: 14px; }
  .metric.full { grid-column: span 2; }
  .metric-top { font-size: 13px; color: #94a3b8; margin-bottom: 8px; }
  .metric-val { font-size: 24px; font-weight: 700; color: #f8fafc; }
  .metric-sub { font-size: 11px; color: #64748b; margin-top: 5px; }
  .bar-bg { width: 100%; height: 6px; background: #14171a; border-radius: 99px; margin-top: 10px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: #22c55e; border-radius: 99px; transition: width 0.4s ease; }
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <div class="title">🌿 GIÁM SÁT CÂY AI</div>
    <div class="live-badge"><span class="dot"></span><span id="sync-time">--:--:--</span></div>
  </div>
  <div class="ai-banner" id="ai-box">
    <div class="ai-label">Đề xuất từ mô hình AI (V2)</div>
    <div class="ai-value" id="v2-status">Đang tải...</div>
  </div>
  <div class="grid">
    <div class="metric">
      <div class="metric-top">💧 Độ ẩm đất (V0)</div>
      <div class="metric-val"><span id="v0-soil">--</span>%</div>
      <div class="bar-bg"><div class="bar-fill" id="soil-bar"></div></div>
    </div>
    <div class="metric">
      <div class="metric-top">🌡️ Nhiệt độ (V1)</div>
      <div class="metric-val"><span id="v1-temp">--</span>°C</div>
      <div class="metric-sub">Ngũ Hành Sơn, Đà Nẵng</div>
    </div>
    <div class="metric">
      <div class="metric-top">🌫️ Độ ẩm không khí (V5)</div>
      <div class="metric-val"><span id="v5-hum">--</span>%</div>
      <div class="metric-sub">Môi trường xung quanh</div>
    </div>
    <div class="metric">
      <div class="metric-top">☀️ Chỉ số UV (V3)</div>
      <div class="metric-val" id="v3-uv">--</div>
      <div class="metric-sub" id="uv-desc">Ngưỡng che nắng: ≥ 7.0</div>
    </div>
    <div class="metric full">
      <div class="metric-top">🌧️ Khả năng mưa 3 giờ tới (V4)</div>
      <div class="metric-val"><span id="v4-rain">--</span>%</div>
      <div class="metric-sub">AI tự động hoãn tưới nếu xác suất mưa ≥ 50%</div>
    </div>
  </div>
</div>
<script>
  const BLYNK_TOKEN = "L6K4RdUibCQg_ssnEuHJ2r0AhT6fWIKt";
  const API_URL = `https://blynk.cloud/external/api/get?token=${BLYNK_TOKEN}&V0&V1&V2&V3&V4&V5`;

  async function updateDashboard() {
    try {
      const res = await fetch(API_URL);
      const data = await res.json();

      const soil = parseFloat(data.V0 ?? 0);
      document.getElementById("v0-soil").innerText = soil.toFixed(1);
      const bar = document.getElementById("soil-bar");
      bar.style.width = Math.min(Math.max(soil, 0), 100) + "%";
      bar.style.background = soil < 35 ? "#38bdf8" : "#22c55e";

      document.getElementById("v1-temp").innerText = data.V1 ?? "--";
      document.getElementById("v5-hum").innerText = data.V5 ?? "--";

      const statusText = String(data.V2 ?? "Chưa có dữ liệu");
      document.getElementById("v2-status").innerText = statusText;
      const aiBox = document.getElementById("ai-box");
      aiBox.className = "ai-banner";
      if (statusText.includes("tưới & che")) aiBox.classList.add("danger");
      else if (statusText.includes("tưới")) aiBox.classList.add("water");
      else if (statusText.includes("che nắng")) aiBox.classList.add("sun");

      const uv = parseFloat(data.V3 ?? 0);
      document.getElementById("v3-uv").innerText = uv.toFixed(1);
      document.getElementById("uv-desc").innerText = uv >= 7 ? "⚠️ Nắng gắt" : (uv >= 3 ? "Mức trung bình" : "Mức an toàn");

      document.getElementById("v4-rain").innerText = data.V4 ?? "0";
      document.getElementById("sync-time").innerText = new Date().toLocaleTimeString("vi-VN");
    } catch (e) {
      document.getElementById("sync-time").innerText = "Mất kết nối";
    }
  }
  updateDashboard();
  setInterval(updateDashboard, 1000);
</script>
</body>
</html>
"""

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

        vn_now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
        current_hour_str = vn_now.strftime("%Y-%m-%dT%H:00")
        idx = hourly["time"].index(current_hour_str)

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
            f"&V0={soil_moisture}&V1={temp}&V2={encoded_status}&V3={uv_index}&V4={rain_prob}&V5={humidity}"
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
                    f"Nhiệt độ: {weather['temp']}°C, Độ ẩm KK: {weather['humidity']}%, "
                    f"UV: {weather['uv_index']}, Khả năng mưa: {weather['rain_prob_3h']}%."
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
