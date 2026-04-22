import cv2
import mediapipe as mp
import pygame
import sounddevice as sd
import numpy as np
import threading
import time

# ----------------- AUDIO / CLAP SETTINGS -----------------
CLAP_THRESHOLD = 0.25   # Loudness needed to count as a clap (tune this)
DOUBLE_CLAP_INTERVAL = 0.7  # Max time (seconds) between 2 claps

running = True
last_clap_time = 0.0    # Time of previous clap

def listen_for_double_clap():
    global running, last_clap_time

    def audio_callback(indata, frames, t, status):
        global running, last_clap_time

        # Volume of current audio chunk
        volume = np.linalg.norm(indata)

        if volume > CLAP_THRESHOLD:
            now = time.time()
            # Check time gap from previous clap
            if now - last_clap_time < DOUBLE_CLAP_INTERVAL:
                print("👏👏 Double clap detected! Closing app...")
                running = False
            else:
                print("👏 First clap detected, waiting for second...")
            last_clap_time = now

    # Open microphone input stream
    with sd.InputStream(callback=audio_callback):
        while running:
            sd.sleep(100)

# ----------------- INIT -----------------
pygame.mixer.init()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

keys = ["C", "D", "E", "F", "G", "A", "B"]
key_width = 90


def draw_piano(img):
    for i, key in enumerate(keys):
        x = i * key_width + 50
        cv2.rectangle(img, (x, 300), (x + key_width, 500), (255, 255, 255), -1)
        cv2.rectangle(img, (x, 300), (x + key_width, 500), (0, 0, 0), 2)
        cv2.putText(img, key, (x + 30, 480),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)


def detect_key_press(x, y):
    if 300 < y < 500:
        for i, key in enumerate(keys):
            x1 = i * key_width + 50
            x2 = (i + 1) * key_width + 50
            if x1 < x < x2:
                return key
    return None


def play_sound(note):
    try:
        pygame.mixer.music.load(f"sounds/{note}.mp3")
        pygame.mixer.music.play()
    except:
        pass

# ----------------- FULLSCREEN WINDOW -----------------
cv2.namedWindow("Virtual Piano", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Virtual Piano",
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

cap = cv2.VideoCapture(0)

# ----------------- START DOUBLE CLAP LISTENER THREAD -----------------
clap_thread = threading.Thread(target=listen_for_double_clap, daemon=True)
clap_thread.start()

# ----------------- HAND TRACKING -----------------
with mp_hands.Hands(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:

    while cap.isOpened() and running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        draw_piano(frame)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                tip = hand_landmarks.landmark[8]
                h, w, _ = frame.shape
                x, y = int(tip.x * w), int(tip.y * h)

                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

                key = detect_key_press(x, y)
                if key:
                    play_sound(key)
                    cv2.putText(frame, f"Playing: {key}", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Info text
        cv2.putText(frame, "DOUBLE CLAP 👏👏 TO CLOSE", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Virtual Piano", frame)

        # ESC fallback
        if cv2.waitKey(1) & 0xFF == 27:
            break

# ----------------- CLEANUP -----------------
running = False
cap.release()
cv2.destroyAllWindows()
