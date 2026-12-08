import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os


def calculate_angle_3d(p1, p2, p3):
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    cos_angle = dot_product / (norm_v1 * norm_v2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle_rad = np.arccos(cos_angle)
    return float(np.degrees(angle_rad))


def extract_metrics(video_path):
    # Путь к модели (файл должен лежать в той же папке, что и этот скрипт)
    model_path = os.path.join(os.path.dirname(__file__), 'pose_landmarker_lite.task')

    # Настройка нового API
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30

    y_coords = []
    angles = []

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # Конвертация BGR в RGB и создание mp.Image
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            # Детекция
            detection_result = landmarker.detect(mp_image)

            if detection_result.pose_landmarks:
                # В новом API результат приходит в виде списка списков
                landmarks = detection_result.pose_landmarks[0]

                # Центр масс (между бедрами)
                hip_y = (landmarks[23].y + landmarks[24].y) / 2
                y_coords.append(hip_y)

                # Угол сгиба колена
                angle = calculate_angle_3d(
                    [landmarks[23].x, landmarks[23].y, landmarks[23].z],
                    [landmarks[25].x, landmarks[25].y, landmarks[25].z],
                    [landmarks[27].x, landmarks[27].y, landmarks[27].z]
                )
                angles.append(angle)

    cap.release()

    if not y_coords:
        return {"error": "Человек не распознан"}

    y_arr = np.array(y_coords)
    y_inverted = 1.0 - y_arr
    height_px = np.max(y_inverted) - np.min(y_inverted)

    dt = 1.0 / fps
    velocity = np.diff(y_inverted) / dt

    return {
        "fps": fps,
        "frames": len(y_coords),
        "height_norm": float(height_px),
        "max_velocity_norm": float(np.max(velocity)),
        "min_knee_angle": float(np.min(angles)) if angles else 0,
        "max_knee_angle": float(np.max(angles)) if angles else 0
    }