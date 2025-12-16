import cv2
import mediapipe as mp
import numpy as np
import random

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.9,
    min_tracking_confidence=0.9)

def draw_snake_game(snake, food, score, width=320, height=240):
    game_frame = np.zeros((height, width, 3), dtype=np.uint8)
    for pt in snake:
        cv2.rectangle(game_frame, pt, (pt[0]+10, pt[1]+10), (0,255,0), -1)
    cv2.rectangle(game_frame, food, (food[0]+10, food[1]+10), (0,0,255), -1)
    cv2.putText(game_frame, f"Score: {score}", (10, 20),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    return game_frame

def get_frame_direction(palm, tip):
    dx, dy = tip[0]-palm[0], tip[1]-palm[1]
    if abs(dx) > abs(dy):
        return (10,0) if dx>0 else (-10,0)
    else:
        return (0,10) if dy>0 else (0,-10)

N = 5
tip_history = []
palm_history = []

cap = cv2.VideoCapture(0)
snake = [(100,100),(90,100),(80,100)]
direction = (10, 0)
food = (random.randrange(0,320,10), random.randrange(0,240,10))
score = 0
move_delay = 6
move_counter = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    disp = cv2.resize(frame, (320,240))
    frame_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    palm = None
    tip = None
    direction_detected = direction

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(disp, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark
            palm_xy = (int(lm[0].x*320), int(lm[0].y*240))
            tip_xy = (int(lm[8].x*320), int(lm[8].y*240))
            cv2.circle(disp, palm_xy, 7, (255,0,0), -1)
            cv2.circle(disp, tip_xy, 10, (0,0,255), -1)
            palm_history.append(palm_xy)
            tip_history.append(tip_xy)
            if len(palm_history) > N:
                palm_history.pop(0)
                tip_history.pop(0)
            palm = tuple(np.mean(palm_history, axis=0).astype(int))
            tip = tuple(np.mean(tip_history, axis=0).astype(int))
            cv2.arrowedLine(disp, palm, tip, (0,255,255), 3)
            direction_detected = get_frame_direction(palm, tip)
            label = { (10,0):'RIGHT', (0,-10):'UP', (-10,0):'LEFT', (0,10):'DOWN' }.get(direction_detected, "")
            cv2.putText(disp, f'Dir: {label}', (10,230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            break

    move_counter += 1
    if move_counter >= move_delay:
        move_counter = 0
        direction = direction_detected
        new_head = (snake[0][0]+direction[0], snake[0][1]+direction[1])
        new_head = (new_head[0]%320, new_head[1]%240)
        # ----- No game over, never ending snake -----
        snake = [new_head] + snake[:-1]
        if abs(new_head[0]-food[0])<10 and abs(new_head[1]-food[1])<10:
            snake.append(snake[-1])
            score += 1
            food = (random.randrange(0,320,10), random.randrange(0,240,10))
    frame_game = draw_snake_game(snake, food, score)
    combined = np.hstack((disp, frame_game))
    cv2.imshow('Perfect Hand Tracking Snake', combined)
    key = cv2.waitKey(1)
    if key == 27: break
    elif key == ord('r'):
        snake = [(100,100),(90,100),(80,100)]
        direction = (10, 0)
        food = (random.randrange(0,320,10), random.randrange(0,240,10))
        score = 0
        tip_history = []
        palm_history = []

cap.release()
cv2.destroyAllWindows()

