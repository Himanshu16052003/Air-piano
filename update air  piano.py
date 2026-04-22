
import cv2
import mediapipe as kp
import pygame

pygame.mixer.init()

mp_hands = kp.solutions.hands
mp_drawing = kp.solutions.drawing_utils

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


def draw_close_button(img):
    cv2.rectangle(img, (500, 20), (620, 70), (0, 0, 255), -1)
    cv2.rectangle(img, (500, 20), (620, 70), (0, 0, 0), 2)
    cv2.putText(img, "CLOSE", (510, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)


def close_button_pressed(x, y):
    return 500 < x < 620 and 20 < y < 70


def play_sound(note):
    try:
        pygame.mixer.music.load(f"sounds/{note}.mp3")
        pygame.mixer.music.play()
    except:
        print("Sound file missing")


# FULL SCREEN WINDOW
cv2.namedWindow("Virtual Piano", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Virtual Piano", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:

    running = True

    while cap.isOpened() and running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        draw_piano(frame)
        draw_close_button(frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks,
                                          mp_hands.HAND_CONNECTIONS)

                tip = hand_landmarks.landmark[8]
                h, w, _ = frame.shape
                x, y = int(tip.x * w), int(tip.y * h)

                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

                if close_button_pressed(x, y):
                    running = False
                    break

                key = detect_key_press(x, y)
                if key:
                    play_sound(key)
                    cv2.putText(frame, f"Playing: {key}", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Virtual Piano", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()



