import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initial settings
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()
prev_x, prev_y = screen_w // 2, screen_h // 2
SMOOTH = 1  # Smoothing coefficient

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Point of the index finger (Landmark 8)
            index_tip = hand_landmarks.landmark[8]

            # Convert coordinates to screen pixels
            mouse_x = int(index_tip.x * screen_w)
            mouse_y = int(index_tip.y * screen_h)

            # Smoothing movements
            smooth_x = prev_x + (mouse_x - prev_x) / SMOOTH
            smooth_y = prev_y + (mouse_y - prev_y) / SMOOTH
            pyautogui.moveTo(smooth_x, smooth_y)
            prev_x, prev_y = smooth_x, smooth_y

            # Detecting closed hands for clicking
            thumb_tip = hand_landmarks.landmark[4]
            distance = np.sqrt((index_tip.x - thumb_tip.x) ** 2 +
                               (index_tip.y - thumb_tip.y) ** 2)

            if distance < 0.03:  # If the fingers come close
                pyautogui.click()
                cv2.putText(frame, "CLICK!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Hand show (optional)
            # mp.solutions.drawing_utils.draw_landmarks(
            #     frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Hand Mouse', frame)
    if cv2.waitKey(1) == 27:  # Exit with the ESC key
        break

cap.release()
cv2.destroyAllWindows()