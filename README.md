# sign-language-detector

# Sign Language Gesture Detector

A real-time sign language gesture detection system using a webcam.  
The project uses MediaPipe hand landmarks and rule-based logic with temporal smoothing to achieve stable and accurate gesture recognition.

---

## Features
- Real-time webcam-based hand tracking
- Robust finger state detection using landmark geometry
- Thumb direction detection (Up / Down / Neutral)
- Gesture stability using temporal smoothing (deque)
- Scale-invariant distance checks for reliable recognition
- Supports graceful exit using keyboard or window close

---

## Supported Gestures
-------------------------- 
 👍 Thumbs Up > YES 
 👎 Thumbs Down > NO 
 ✌ Index + Middle > PEACE 
 ✋ Open Palm > HELLO 
 🤙 Pinky + Thumb > CALL 
  Others > UNKNOWN 

---

##  How It Works
- MediaPipe detects 21 hand landmarks per frame
- Finger openness is determined using TIP–PIP landmark comparison
- Thumb direction is detected using relative Y-axis positioning
- Gesture rules are applied using geometric constraints
- A short gesture history buffer smooths the final output

---

##  Controls
- **Press `q`** to quit
- **Click window close (❌)** to exit safely

---

## 🛠️ Installation
pip install -r requirements.txt

```bash
pip install -r requirements.txt
