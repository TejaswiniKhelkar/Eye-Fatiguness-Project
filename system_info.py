import platform
import cv2
import mediapipe as mp

print("System:", platform.system())
print("Processor:", platform.processor())
print("OpenCV version:", cv2.__version__)
print("MediaPipe version:", mp.__version__)