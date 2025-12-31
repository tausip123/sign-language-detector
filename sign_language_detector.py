import cv2
import mediapipe as mp
import math
from collections import deque

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Temporal smoothing
SMOOTH_N = 5
gesture_history = deque(maxlen=SMOOTH_N)

def lmk(hand, lm):
    return hand.landmark[lm]

def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def is_finger_open(hand, tip_lm, pip_lm):
    tip = lmk(hand, tip_lm)
    pip = lmk(hand, pip_lm)
    # TIP above PIP (y smaller) means finger extended
    return 1 if tip.y < pip.y - 0.02 else 0

def thumb_status(hand):
    tip = lmk(hand, mp_hands.HandLandmark.THUMB_TIP)
    mcp = lmk(hand, mp_hands.HandLandmark.THUMB_MCP)

    # Corrected logic: y increases downward in MediaPipe
    if tip.y < mcp.y - 0.03:
        thumb_dir = "up"
    elif tip.y > mcp.y + 0.03:
        thumb_dir = "down"
    else:
        thumb_dir = "neutral"

    # Thumb openness check
    ip = lmk(hand, mp_hands.HandLandmark.THUMB_IP)
    thumb_open = dist(tip, mcp) > dist(ip, mcp) * 0.95

    return thumb_dir, 1 if thumb_open else 0

def finger_status(hand):
    index_open = is_finger_open(hand, mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP)
    middle_open = is_finger_open(hand, mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP)
    ring_open = is_finger_open(hand, mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP)
    pinky_open = is_finger_open(hand, mp_hands.HandLandmark.PINKY_TIP, mp_hands.HandLandmark.PINKY_PIP)

    thumb_dir, thumb_open = thumb_status(hand)
    fingers = [thumb_open, index_open, middle_open, ring_open, pinky_open]
    return fingers, thumb_dir

def is_peace(hand, fingers):
    # Index & middle open, ring & pinky closed
    cond_base = (fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0)
    if not cond_base:
        return False

    # Require visible separation between index & middle
    idx_tip = lmk(hand, mp_hands.HandLandmark.INDEX_FINGER_TIP)
    mid_tip = lmk(hand, mp_hands.HandLandmark.MIDDLE_FINGER_TIP)
    sep = dist(idx_tip, mid_tip)

    wrist = lmk(hand, mp_hands.HandLandmark.WRIST)
    mid_mcp = lmk(hand, mp_hands.HandLandmark.MIDDLE_FINGER_MCP)
    scale = dist(wrist, mid_mcp)

    return sep > max(0.22 * scale, 0.03)

def detect_sign(hand, fingers, thumb_dir):
    # YES / NO – only thumb open
    if fingers[0] == 1 and sum(fingers[1:]) == 0:
        if thumb_dir == "up":
            return "YES"
        elif thumb_dir == "down":
            return "NO"

    # PEACE
    if is_peace(hand, fingers):
        return "PEACE"

    # HELLO
    if fingers == [1, 1, 1, 1, 1]:
        return "HELLO"

    # EMERGENCY – only pinky up
    if fingers == [1, 0, 0, 0, 1]:
        return "CALL"

    return "UNKNOWN"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)
    gesture = "No Hand"

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        fingers, thumb_dir = finger_status(hand_landmarks)
        gesture_candidate = detect_sign(hand_landmarks, fingers, thumb_dir)

        # Smooth output
        gesture_history.append(gesture_candidate)
        gesture = max(set(gesture_history), key=gesture_history.count)

        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Sign: {gesture}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow("Sign Language Detector (Updated)", frame)

    # Quit with 'q' or window close
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if cv2.getWindowProperty("Sign Language Detector (Updated)", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()