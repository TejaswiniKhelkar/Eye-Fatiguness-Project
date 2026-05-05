import cv2
import numpy as np
import mediapipe as mp

WEBCAM = 0

RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

mp_face_mesh = mp.solutions.face_mesh

cap = cv2.VideoCapture(WEBCAM)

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
        img_h, img_w = frame.shape[:2]

        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:

            all_landmarks = np.array(
                [np.multiply([p.x, p.y], [img_w, img_h]).astype(int)
                 for p in results.multi_face_landmarks[0].landmark])

            x, y, w, h = cv2.boundingRect(all_landmarks)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 205, 50), 2)

            right_eye = all_landmarks[RIGHT_EYE]
            left_eye = all_landmarks[LEFT_EYE]

            cv2.polylines(frame, [left_eye], True, (152, 251, 152), 1, cv2.LINE_AA)
            cv2.polylines(frame, [right_eye], True, (152, 251, 152), 1, cv2.LINE_AA)

        cv2.imshow('Fatigue Detector', frame)

        key = cv2.waitKey(1)
        if key == 27:
            break

cap.release()
cv2.destroyAllWindows()