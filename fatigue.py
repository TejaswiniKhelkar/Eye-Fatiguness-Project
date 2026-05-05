import cv2
import pygame
import numpy as np
import pandas as pd
import mediapipe as mp
import time
from threading import Thread
from matplotlib import pyplot as plt

WEBCAM = 0
ALARM_ON = False
MOVING_AVG_WINDOW = 10
ALARM_DELAY = 2200         
EYE_OPEN_THRESHOLD = 0.3
DROWSY_FRAME_COUNTER = 1
CONSECUTIVE_FRAMES_FOR_ALARM = 40

SCAN_DURATION = 30   

eye_opening_history = []
right_eye_distances = []
left_eye_distances = []

data = pd.DataFrame(columns=["Average_Eye_Opening"])

RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYE  = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(WEBCAM)
start_time = time.time()

def calculate_eye_opening(points):
    A = np.linalg.norm(points[15] - points[1])
    B = np.linalg.norm(points[14] - points[2])
    C = np.linalg.norm(points[13] - points[3])
    D = np.linalg.norm(points[12] - points[4])
    E = np.linalg.norm(points[11] - points[5])
    F = np.linalg.norm(points[10] - points[6])
    G = np.linalg.norm(points[9]  - points[7])
    H = np.linalg.norm(points[0]  - points[8])
    return (A + B + C + D + E + F + G) / (2 * H)

pygame.init()
ALARM_SOUND = pygame.mixer.Sound("alarme.wav")

def play_alarm():
    while True:
        ALARM_SOUND.play()
        pygame.time.wait(ALARM_DELAY)


plt.figure("Live Graph", figsize=(6,4))

with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:

            landmarks = np.array(
                [np.multiply([p.x, p.y], [w, h]).astype(int)
                 for p in results.multi_face_landmarks[0].landmark])

            x, y, bw, bh = cv2.boundingRect(landmarks)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (50, 205, 50), 2)

            right_eye = landmarks[RIGHT_EYE]
            left_eye  = landmarks[LEFT_EYE]

            cv2.polylines(frame, [right_eye], True, (152, 251, 152), 1)
            cv2.polylines(frame, [left_eye],  True, (152, 251, 152), 1)

            right_val = calculate_eye_opening(right_eye)
            left_val  = calculate_eye_opening(left_eye)

            right_eye_distances.append(right_val)
            left_eye_distances.append(left_val)

            if len(right_eye_distances) > MOVING_AVG_WINDOW:
                right_eye_distances.pop(0)
            if len(left_eye_distances) > MOVING_AVG_WINDOW:
                left_eye_distances.pop(0)

            right_avg = np.mean(right_eye_distances)
            left_avg  = np.mean(left_eye_distances)
            avg_eye_opening = (right_avg + left_avg) / 2

            data = pd.concat(
                [data, pd.DataFrame({"Average_Eye_Opening": [avg_eye_opening]})],
                ignore_index=True)

            
            plt.clf()
            plt.plot(data["Average_Eye_Opening"], color="blue")
            plt.title("Live Eye Opening")
            plt.xlabel("Frames")
            plt.ylabel("Opening")
            plt.grid(True)
            plt.pause(0.001)

            cv2.putText(frame, f"Average opening: {avg_eye_opening:.2f}",
                        (200, 20), 0, 0.7, (255, 105, 65), 2)

            cv2.putText(frame, f"Left Eye: {left_avg:.2f}",
                        (10, 450), 0, 0.5, (0, 215, 255), 2)

            cv2.putText(frame, f"Right Eye: {right_avg:.2f}",
                        (10, 470), 0, 0.5, (0, 215, 255), 2)
            
            if avg_eye_opening < EYE_OPEN_THRESHOLD:
                DROWSY_FRAME_COUNTER += 1
                if DROWSY_FRAME_COUNTER > CONSECUTIVE_FRAMES_FOR_ALARM and not ALARM_ON:
                    ALARM_ON = True
                    Thread(target=play_alarm, daemon=True).start()
                    cv2.putText(frame, "[ALERT] FATIGUE!",
                                (230, 45), 0, 0.6, (0, 0, 255), 3)
            else:
                DROWSY_FRAME_COUNTER = 0
                ALARM_ON = False

        elapsed = time.time() - start_time
        remaining = int(SCAN_DURATION - elapsed)
        cv2.putText(frame, f"Time left: {remaining}s",
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2)

        cv2.imshow("Fatigue Detector - Igor Moreira", frame)

        if elapsed >= SCAN_DURATION:
            print("Auto scan finished")
            plt.close('all')
            cap.release()
            cv2.destroyAllWindows()
            break

data.to_csv("dataset_csv.csv", index=False)

df = pd.read_csv("dataset_csv.csv")

if len(df) == 0:
    print("No data recorded.")
    exit()

final_value = df["Average_Eye_Opening"].iloc[-1]

if final_value > 0.70:
    status = "NORMAL"
    color = "green"
elif final_value > 0.55:
    status = "MILD FATIGUE"
    color = "orange"
else:
    status = "HIGH FATIGUE"
    color = "red"

plt.figure(figsize=(8,5))
plt.plot(df["Average_Eye_Opening"], label="Average Eye Opening")
plt.xlabel("Frames")
plt.ylabel("Eye Opening")
plt.title("Final Graph - Average Eye Opening")
plt.grid()
plt.legend()

plt.text(
    0.5, -0.15,
    f"Fatigue Status: {status}",
    transform=plt.gca().transAxes,
    ha="center",
    fontsize=14,
    color=color,
    weight="bold"
)

plt.tight_layout()
plt.show()