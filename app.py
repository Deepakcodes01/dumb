from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import os
import threading
import time
import cv2

from yolov8_detect import run_yolo_detection
from traffic_predictor import load_lstm_model
from route_suggester import get_alternate_route

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

UPLOAD_FOLDER = "static/uploads"
LIVE_FOLDER = "static/live_frames"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LIVE_FOLDER, exist_ok=True)

# Load LSTM model
lstm_model, scaler, data_scaled = load_lstm_model()

def predict_traffic_category(count):
    if count < 10:
        return "Low Traffic"
    elif count < 25:
        return "Moderate Traffic"
    else:
        return "Heavy Traffic"

def process_stream(stream_url, node_lat, node_lon):
    cap = cv2.VideoCapture(stream_url)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_path = os.path.join(LIVE_FOLDER, "frame.jpg")
        cv2.imwrite(frame_path, frame)

        detected_path, count = run_yolo_detection(frame_path)

        # Predict traffic with LSTM
        last_10 = data_scaled[-10:].reshape(1, 10, 1)
        predicted = lstm_model.predict(last_10)
        predicted_val = scaler.inverse_transform(predicted)[0][0]

        traffic_level = predict_traffic_category(count)

        socketio.emit('traffic_update', {
            "lat": node_lat,
            "lon": node_lon,
            "detected_path": detected_path,
            "vehicle_count": count,
            "predicted_value": round(float(predicted_val), 2),
            "traffic_level": traffic_level
        })

        if traffic_level == "Heavy Traffic":
            route = get_alternate_route(node_lat, node_lon, 13.0358, 80.2580)
            socketio.emit('route_suggest', {"route": route})

        time.sleep(5)

    cap.release()

@app.route('/')
def index():
    camera_info = {
        "url": "https://streaming.rijkswaterstaat.nl/rtplive?cam=2469",  # example public traffic cam
        "lat": 13.0827,
        "lng": 80.2707,
        "name": "Anna Salai Junction"
    }
    return render_template('index.html', camera=camera_info)

@app.route('/start_feed', methods=['POST'])
def start_feed():
    data = request.json
    stream_url = data.get("url")
    lat = data.get("lat")
    lon = data.get("lon")

    thread = threading.Thread(target=process_stream, args=(stream_url, lat, lon))
    thread.daemon = True
    thread.start()

    return jsonify({"status": "started"})

if __name__ == '__main__':
    socketio.run(app, debug=True)
