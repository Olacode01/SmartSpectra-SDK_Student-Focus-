# 🎓 Student Focus Tracker

A real-time focus monitoring app using your webcam, DeepFace emotion detection,
and Presage SmartSpectra biometric vitals.

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your Presage API key
```bash
cp .env.example .env
# Edit .env and add your key from https://physiology.presagetech.com
```
Or set it directly in your terminal:
```bash
export SMARTSPECTRA_API_KEY="your_key_here"
```

### 3. Run the app
```bash
python app.py
```

### 4. Open your browser
```
http://127.0.0.1:5000
```

---

## 📊 Features
- 🎯 Real-time focus score (0–100)
- 😊 Emotion detection (happy, neutral, sad, angry...)
- 📈 Live focus chart over time
- 🚨 Distraction alerts
- 💓 Presage vitals (pulse, breathing, stress)
- ⏱️ Session timer with breakdown

## 🛠 Tech Stack
| Tool | Purpose |
|------|---------|
| Flask | Web server |
| OpenCV | Camera capture |
| DeepFace | Emotion detection |
| Chart.js | Live focus chart |
| Presage SmartSpectra | Biometric vitals |

## 📁 Project Structure
```
student_focus_tracker/
├── app.py              ← Main Flask app
├── requirements.txt    ← Python dependencies
├── .env.example        ← Environment variables template
├── templates/
│   └── index.html      ← Dashboard UI
└── static/
    ├── css/
    └── js/
```
