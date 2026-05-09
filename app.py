import os
import cv2
import time
import json
import base64
import threading
import numpy as np
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request
from deepface import DeepFace

app = Flask(__name__)

# ── State ──────────────────────────────────────────────
session_data = {
    "running": False,
    "start_time": None,
    "focus_score": 100,
    "emotion": "neutral",
    "blink_count": 0,
    "distraction_count": 0,
    "face_detected": False,
    "focus_history": [],       # list of {time, score}
    "emotion_history": [],     # list of {time, emotion}
    "alerts": [],
    "total_focused_time": 0,
    "total_distracted_time": 0,
    "presage_vitals": {
        "pulse": "--",
        "breathing": "--",
        "stress": "--"
    }
}

camera = None
camera_lock = threading.Lock()
last_analysis_time = 0
ANALYSIS_INTERVAL = 2.0   # analyse emotion every 2 seconds

# Focus emotions (contributes positively)
FOCUS_EMOTIONS    = {"neutral", "happy", "surprise"}
DISTRACT_EMOTIONS = {"angry", "disgust", "fear", "sad"}

# ── Helpers ────────────────────────────────────────────
def compute_focus_score(emotion, face_detected):
    """Return a focus score 0-100 based on current state."""
    if not face_detected:
        return max(0, session_data["focus_score"] - 5)   # penalty for no face
    if emotion in FOCUS_EMOTIONS:
        return min(100, session_data["focus_score"] + 2)
    if emotion in DISTRACT_EMOTIONS:
        return max(0, session_data["focus_score"] - 8)
    return session_data["focus_score"]   # hold steady

def get_focus_label(score):
    if score >= 80: return "Highly Focused 🎯"
    if score >= 60: return "Focused 😊"
    if score >= 40: return "Partially Focused 😐"
    if score >= 20: return "Distracted 😕"
    return "Very Distracted 😩"

def get_focus_color(score):
    if score >= 80: return "#22c55e"
    if score >= 60: return "#84cc16"
    if score >= 40: return "#eab308"
    if score >= 20: return "#f97316"
    return "#ef4444"

def add_alert(message):
    session_data["alerts"].append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "message": message
    })
    if len(session_data["alerts"]) > 20:
        session_data["alerts"].pop(0)

# ── Video stream generator ─────────────────────────────
def generate_frames():
    global camera, last_analysis_time

    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    while session_data["running"]:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)   # mirror
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        face_detected = len(faces) > 0
        session_data["face_detected"] = face_detected

        now = time.time()

        # ── Emotion analysis every N seconds ──
        if face_detected and (now - last_analysis_time) >= ANALYSIS_INTERVAL:
            try:
                result = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )
                emotion = result[0]["dominant_emotion"] if isinstance(result, list) else result["dominant_emotion"]
                session_data["emotion"] = emotion

                # Update history
                elapsed = round(now - session_data["start_time"], 1) if session_data["start_time"] else 0
                session_data["emotion_history"].append({"time": elapsed, "emotion": emotion})

                if emotion in DISTRACT_EMOTIONS:
                    session_data["distraction_count"] += 1
                    add_alert(f"Distraction detected: {emotion}")

            except Exception:
                pass
            last_analysis_time = now

        # ── Update focus score ──
        new_score = compute_focus_score(session_data["emotion"], face_detected)
        session_data["focus_score"] = new_score
        elapsed = round(now - session_data["start_time"], 1) if session_data["start_time"] else 0
        if len(session_data["focus_history"]) == 0 or \
           elapsed - session_data["focus_history"][-1]["time"] >= 1.0:
            session_data["focus_history"].append({"time": elapsed, "score": new_score})

        # Update focused/distracted time
        if face_detected and session_data["emotion"] in FOCUS_EMOTIONS:
            session_data["total_focused_time"] += 0.033
        else:
            session_data["total_distracted_time"] += 0.033

        if not face_detected:
            add_alert("⚠️ Face not detected — are you still there?") if \
                len(session_data["alerts"]) == 0 or \
                session_data["alerts"][-1]["message"] != "⚠️ Face not detected — are you still there?" \
                else None

        # ── Draw on frame ──
        score = session_data["focus_score"]
        color_map = {
            score >= 80: (34, 197, 94),
            score >= 60: (132, 204, 22),
            score >= 40: (234, 179, 8),
            score >= 20: (249, 115, 22),
        }
        bgr = next((v for k, v in color_map.items() if k), (239, 68, 68))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), bgr, 2)
            cv2.rectangle(frame, (x, y-30), (x+w, y), bgr, -1)
            cv2.putText(frame, session_data["emotion"].capitalize(),
                        (x+5, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # HUD overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (250, 70), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
        cv2.putText(frame, f"Focus: {score}%", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr, 2)
        cv2.putText(frame, get_focus_label(score), (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # Encode
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    # Release camera when done
    with camera_lock:
        if camera:
            camera.release()
            camera = None

# ── Routes ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/start", methods=["POST"])
def start_session():
    global last_analysis_time
    session_data.update({
        "running": True,
        "start_time": time.time(),
        "focus_score": 100,
        "emotion": "neutral",
        "blink_count": 0,
        "distraction_count": 0,
        "face_detected": False,
        "focus_history": [],
        "emotion_history": [],
        "alerts": [],
        "total_focused_time": 0,
        "total_distracted_time": 0,
    })
    last_analysis_time = 0
    return jsonify({"status": "started"})

@app.route("/stop", methods=["POST"])
def stop_session():
    session_data["running"] = False
    return jsonify({"status": "stopped"})

@app.route("/stats")
def stats():
    elapsed = round(time.time() - session_data["start_time"], 0) \
              if session_data["start_time"] and session_data["running"] else 0
    mins, secs = divmod(int(elapsed), 60)
    return jsonify({
        "focus_score":         session_data["focus_score"],
        "focus_label":         get_focus_label(session_data["focus_score"]),
        "focus_color":         get_focus_color(session_data["focus_score"]),
        "emotion":             session_data["emotion"],
        "face_detected":       session_data["face_detected"],
        "distraction_count":   session_data["distraction_count"],
        "elapsed":             f"{mins:02d}:{secs:02d}",
        "focus_history":       session_data["focus_history"][-60:],
        "alerts":              session_data["alerts"][-5:],
        "total_focused":       round(session_data["total_focused_time"] / 60, 1),
        "total_distracted":    round(session_data["total_distracted_time"] / 60, 1),
        "presage_vitals":      session_data["presage_vitals"],
        "running":             session_data["running"],
    })

@app.route("/update_vitals", methods=["POST"])
def update_vitals():
    """Endpoint for Presage vitals (pulse, breathing, stress)."""
    data = request.json
    session_data["presage_vitals"].update(data)
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("🎓 Student Focus Tracker starting...")
    print("📷 Open http://127.0.0.1:5000 in your browser")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
