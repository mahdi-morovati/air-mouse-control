import math
import cv2
import mediapipe as mp
import pyautogui # mouse control package
import numpy as np

# Initial settings
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1, # Detect just one hand
    min_detection_confidence=0.8, # Minimum hand recognition confidence
    min_tracking_confidence=0.8) # Minimum hand tracking assurance

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size() # get screen size
prev_x, prev_y = screen_w // 2, screen_h // 2 # mouse initial position
SMOOTH = 3  # Smoothing coefficient
drag_mode = False # Drag mode (press and hold click)

# Key points of the hand
INDEX_TIP = 8 # Tip of the index finger
THUMB_TIP = 4 # Tip of the thumb
MIDDLE_TIP = 12 # Middle fingertip
PINKY_TIP = 20 # Little fingertip

# Calculate the distance between two points in Euclidean form.
def get_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1) # Flip the image horizontally
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame) # Image processing for hand recognition

    if results.multi_hand_landmarks: # If the hand is detected
        hand_landmarks = results.multi_hand_landmarks[0] # Coordinates of hand points

        # Get fingertip coordinates
        index_tip = hand_landmarks.landmark[INDEX_TIP]
        thumb_tip = hand_landmarks.landmark[THUMB_TIP]
        middle_tip = hand_landmarks.landmark[MIDDLE_TIP]
        pinky_tip = hand_landmarks.landmark[PINKY_TIP]

        # Converting index finger coordinates to mouse position
        mouse_x = int(index_tip.x * screen_w)
        mouse_y = int(index_tip.y * screen_h)

        # Smoothing mouse movement
        smooth_x = prev_x + (mouse_x - prev_x) / SMOOTH
        smooth_y = prev_y + (mouse_y - prev_y) / SMOOTH
        pyautogui.moveTo(smooth_x, smooth_y)  # mouse movement
        prev_x, prev_y = smooth_x, smooth_y  # save current position

        # Calculate distance between fingers
        index_thumb_dist = get_distance(thumb_tip, index_tip)
        index_middle_dist = get_distance(thumb_tip, middle_tip)
        index_pinky_dist = get_distance(thumb_tip, pinky_tip)

        # 1. Left click detection (index finger and thumb contact)
        if index_thumb_dist < 0.03:
            pyautogui.click()  # کلیک چپ
            cv2.putText(frame, "LEFT CLICK", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 2. Right-click detection (thumb and middle finger contact)
        elif index_middle_dist < 0.04:
            pyautogui.rightClick()  # کلیک راست
            cv2.putText(frame, "RIGHT CLICK", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 3. Scroll detection (thumb and pinky finger touch)
        elif index_pinky_dist < 0.04:
            scroll_dir = 1 if middle_tip.y < index_tip.y else -1
            pyautogui.scroll(10 * scroll_dir)  # Scroll
            cv2.putText(frame, "SCROLL " + ("UP" if scroll_dir == 1 else "DOWN"),
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # 4. Drag detection (closed fist - all fingers in contact with thumb)
        elif all(get_distance(hand_landmarks.landmark[i], thumb_tip) < 0.05
                 for i in [8, 12, 16, 20]):
            if not drag_mode:
                pyautogui.mouseDown()  # Start Drag
                drag_mode = True
                cv2.putText(frame, "DRAG", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        else:
            if drag_mode:
                pyautogui.mouseUp()  # Edn drag
                drag_mode = False

        # Show hand points and connections
        mp.solutions.drawing_utils.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
            mp.solutions.drawing_styles.get_default_hand_connections_style())

        # Display output image
    cv2.imshow('Advanced Hand Mouse', frame)
    if cv2.waitKey(1) == 27:  # Exit with the ESC key
        break

# Resource liberation
cap.release()
cv2.destroyAllWindows()