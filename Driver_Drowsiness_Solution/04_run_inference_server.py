import os
import argparse
import base64
import math
import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v2
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from desktop_alert_system import Alerter

app = Flask(__name__, template_folder='frontend_assets', static_folder='frontend_assets')
socketio = SocketIO(app, cors_allowed_origins="*")

landmarker = None
alerter = None
cnn_model = None
cnn_transform = None
device = None
EAR_THRESHOLD = 0.25  # Same threshold used in step1 for labeling
CLASS_NAMES = ['awake', 'drowsy']  # ImageFolder alphabetical order


def calculate_ear(eye):
    """Calculate Eye Aspect Ratio (EAR) from 6 eye landmark points."""
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear


def load_cnn_model(model_path):
    """Load the trained MobileNetV2 drowsiness classifier."""
    global cnn_model, cnn_transform, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Rebuild the same architecture as step2_train.py
    model = mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)

    # Load trained weights
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    cnn_model = model

    # Same transform as step2_train.py (without augmentation)
    cnn_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print(f"MobileNetV2 loaded from {model_path} on {device}")


def predict_with_cnn(face_img):
    """Run the trained MobileNetV2 CNN on a cropped face image.
    Returns (class_name, confidence)."""
    if cnn_model is None or face_img is None:
        return None, 0.0

    try:
        # Convert BGR to RGB
        rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        input_tensor = cnn_transform(rgb_face).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = cnn_model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)

        class_name = CLASS_NAMES[predicted.item()]
        return class_name, confidence.item()
    except Exception as e:
        print(f"CNN prediction error: {e}")
        return None, 0.0


def crop_face(img, landmarks):
    """Crop face region from image using MediaPipe landmarks."""
    h, w, _ = img.shape

    # Get bounding box from landmarks
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]

    x_min = max(0, int(min(xs)) - 20)
    y_min = max(0, int(min(ys)) - 20)
    x_max = min(w, int(max(xs)) + 20)
    y_max = min(h, int(max(ys)) + 20)

    face_crop = img[y_min:y_max, x_min:x_max]

    if face_crop.size == 0:
        return None
    return face_crop


def init_system(threshold_seconds=3.0, model_path='./saved_models/drowsiness_model.pth'):
    global landmarker, alerter

    # Initialize MediaPipe Face Landmarker (same as step1)
    if not os.path.exists('face_landmarker.task'):
        print("Downloading face_landmarker.task...")
        import urllib.request
        urllib.request.urlretrieve(
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
            'face_landmarker.task'
        )

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='face_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE
    )
    landmarker = FaceLandmarker.create_from_options(options)

    # Load trained CNN model
    if os.path.exists(model_path):
        load_cnn_model(model_path)
    else:
        print(f"WARNING: Model not found at {model_path}. Using EAR-only mode.")

    alerter = Alerter(threshold_seconds=threshold_seconds)
    print(f"System initialized. Alert threshold: {threshold_seconds}s")
    if cnn_model:
        print("Mode: MobileNetV2 CNN + EAR (dual detection)")
    else:
        print("Mode: EAR-only (no CNN model found)")


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/mobile')
def mobile():
    """Serve the standalone mobile DMS page for testing."""
    mobile_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mobile_interface.html')
    with open(mobile_path, 'r', encoding='utf-8') as f:
        return f.read()


# ─── Alert Configuration API ───────────────────────────────────────────

@app.route('/api/alert/config', methods=['GET'])
def get_alert_config():
    """Get current alert system configuration."""
    if alerter:
        config = alerter.get_config()
        config['cnn_enabled'] = cnn_model is not None
        config['device'] = str(device) if device else 'N/A'
        return jsonify(config)
    return jsonify({"error": "Alerter not initialized"}), 500


@app.route('/api/alert/threshold', methods=['POST'])
def set_alert_threshold():
    """Set the drowsiness threshold in seconds."""
    data = request.get_json()
    if not data or 'seconds' not in data:
        return jsonify({"error": "Missing 'seconds' field"}), 400

    seconds = float(data['seconds'])
    if seconds < 1:
        return jsonify({"error": "Threshold must be at least 1 second"}), 400

    alerter.threshold = seconds
    print(f"Alert threshold updated to {alerter.threshold}s")
    return jsonify({"threshold_seconds": alerter.threshold})


@app.route('/api/alert/volume', methods=['POST'])
def set_alert_volume():
    """Set the alarm volume (0.0 to 1.0)."""
    data = request.get_json()
    if not data or 'volume' not in data:
        return jsonify({"error": "Missing 'volume' field"}), 400

    volume = float(data['volume'])
    alerter.set_volume(volume)
    return jsonify({"volume": max(0.0, min(1.0, volume))})


@app.route('/api/alert/dismiss', methods=['POST'])
def dismiss_alert():
    """Force-dismiss the current alarm."""
    if alerter:
        alerter.force_stop()
    return jsonify({"status": "dismissed"})


# ─── WebSocket Frame Handling ───────────────────────────────────────────

@socketio.on('frame')
def handle_frame(data):
    if not data:
        return

    try:
        header, encoded = data.split(",", 1)
        image_data = base64.b64decode(encoded)
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return

        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = landmarker.detect(mp_image)

        label = "awake"  # Default if no face detected
        ear_value = 0.0
        cnn_label = None
        cnn_conf = 0.0
        ear_label = "awake"

        if results.face_landmarks and len(results.face_landmarks) > 0:
            landmarks = results.face_landmarks[0]
            h, w, _ = img.shape

            # ── EAR Detection ───────────────────────
            left_eye_indices = [33, 160, 158, 133, 153, 144]
            right_eye_indices = [362, 385, 387, 263, 373, 380]

            left_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in left_eye_indices]
            right_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in right_eye_indices]

            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            ear_value = (left_ear + right_ear) / 2.0
            ear_label = "drowsy" if ear_value < EAR_THRESHOLD else "awake"

            # ── CNN Detection (MobileNetV2) ─────────
            if cnn_model is not None:
                face_crop = crop_face(img, landmarks)
                cnn_label, cnn_conf = predict_with_cnn(face_crop)

            # ── Fusion: Combine EAR + CNN ───────────
            if cnn_model is not None and cnn_label is not None:
                # Both agree → high confidence decision
                if ear_label == cnn_label:
                    label = ear_label
                # CNN says drowsy with high confidence → trust CNN
                elif cnn_label == "drowsy" and cnn_conf > 0.7:
                    label = "drowsy"
                # EAR says drowsy (eyes clearly closed) → trust EAR
                elif ear_label == "drowsy" and ear_value < 0.20:
                    label = "drowsy"
                # Disagreement with low confidence → default to awake (safety: avoid false alarms)
                else:
                    label = "awake"
            else:
                # No CNN available, use EAR only
                label = ear_label

        # Update alert system with current label
        alert_state = alerter.update(label)

        emit("prediction", {
            "label": label,
            "ear": round(ear_value, 3),
            "ear_label": ear_label,
            "cnn_label": cnn_label if cnn_label else "N/A",
            "cnn_conf": round(cnn_conf, 3) if cnn_label else 0,
            "alert_level": alert_state["alert_level"],
            "alarm_active": alert_state["alarm_active"],
            "drowsy_duration": alert_state["drowsy_duration"],
            "time_remaining": alert_state["time_remaining"],
            "threshold": alert_state["threshold"],
        })
    except Exception as e:
        print(f"Error handling frame: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--threshold", type=float, default=3.0,
                        help="Seconds of drowsiness before alarm triggers (default: 3)")
    parser.add_argument("--model", type=str, default="./saved_models/drowsiness_model.pth",
                        help="Path to trained MobileNetV2 model")
    args = parser.parse_args()

    init_system(threshold_seconds=args.threshold, model_path=args.model)
    print(f"Server starting on port {args.port}...")
    socketio.run(app, host='0.0.0.0', port=args.port, allow_unsafe_werkzeug=True)
