import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import math


def calculate_angle_3d(p1, p2, p3):
    """Вычисляет угол между тремя точками в 3D-пространстве."""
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


def generate_video_recommendations(metrics, sport_type="gym"):
    """Формирует рекомендации на основе всех рассчитанных метрик."""
    recs = []

    # Извлекаем метрики (с защитой от отсутствия ключей)
    height = metrics.get("Высота подъема ЦМ", 0)
    tilt = metrics.get("Средний наклон корпуса", 0)
    asymmetry = metrics.get("Асимметрия таза", 0)
    min_knee = metrics.get("Мин. угол колена (амортизация)", 0)
    max_knee = metrics.get("Макс. угол колена (выпрямление)", 0)
    leg_split = metrics.get("Амплитуда ног (шпагат)", 0)
    elbow = metrics.get("Угол локтя", 180)
    sway = metrics.get("Колебания корпуса", 0)
    twist = metrics.get("Макс. скрутка корпуса", 0)
    arm_asym = metrics.get("Асимметрия рук", 0)

    # --- ОБЩИЕ ПРОВЕРКИ ---
    if height < 0.15:
        recs.append("Низкая высота прыжка. Необходима взрывная сила отталкивания.")
    if asymmetry > 0.03:
        recs.append("Перекос таза. Ось вращения смещается. Работайте над симметрией.")

    if sport_type == "wushu":
        # --- ЛОГИКА ДЛЯ УШУ (КМС) ---
        if tilt > 20:
            recs.append(f"Сильный наклон корпуса ({tilt:.1f}°). Проверьте работу мышц кора.")

        if min_knee > 110:
            recs.append("Жесткое приземление. Требуется бесшумная амортизация (сгибайте колени).")
        elif min_knee < 70 and min_knee > 0:
            recs.append("Слишком глубокий присед. Теряется импульс для перехода в стойку.")

        if max_knee < 160:
            recs.append("Недостаточное выпрямление ног в прыжке.")

        if twist < 300:
            recs.append(f"Недостаточная скрутка корпуса ({twist:.1f}°). Для вращений требуется больше импульса.")

    else:
        # --- ЛОГИКА ДЛЯ ГИМНАСТИКИ (КМС) ---
        if sway > 0.05:
            recs.append(
                f"Сильные колебания корпуса (разброс {sway:.3f}). Напрягите мышцы кора для стабильного равновесия.")
        elif tilt > 15:
            recs.append(f"Наклон корпуса ({tilt:.1f}°). Держите спину строго вертикально.")

        if leg_split < 170:
            recs.append(f"Шпагат не дотянут ({leg_split:.1f}°). Для КМС требуется 180°.")

        if max_knee > 178:
            recs.append("Переразгибание колена (>178°). Опасно для суставов.")

        if elbow < 165:
            recs.append(f"Рука согнута в локте ({elbow:.1f}°). Потеря силы броска.")

        if arm_asym > 20:
            recs.append(f"Асимметрия рук ({arm_asym:.1f}°). Работайте над синхронностью рук.")

        if min_knee > 110:
            recs.append("Жесткое приземление. Смягчайте прыжок коленями.")

    if not recs:
        recs.append("Биомеханика движения соответствует уровню КМС. Критических ошибок не выявлено.")

    return recs


def extract_metrics(video_path, sport_type="gym"):
    model_path = os.path.join(os.path.dirname(__file__), 'pose_landmarker_lite.task')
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
    x_coords = []
    knee_angles = []
    shoulder_angles = []
    hip_asymmetries = []
    leg_splits = []
    elbow_angles = []
    twists = []
    arm_asymmetries = []

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            detection_result = landmarker.detect(mp_image)

            if detection_result.pose_landmarks:
                lm = detection_result.pose_landmarks[0]

                # 1. Центр масс (X и Y)
                hip_x = (lm[23].x + lm[24].x) / 2
                hip_y = (lm[23].y + lm[24].y) / 2
                x_coords.append(hip_x)
                y_coords.append(hip_y)

                # 2. Угол колена
                knee_angles.append(calculate_angle_3d(
                    [lm[23].x, lm[23].y, lm[23].z],
                    [lm[25].x, lm[25].y, lm[25].z],
                    [lm[27].x, lm[27].y, lm[27].z]
                ))

                # 3. Наклон корпуса
                dx = lm[12].x - lm[11].x
                dy = lm[12].y - lm[11].y
                tilt = abs(math.degrees(math.atan2(dy, dx)))
                if tilt > 90: tilt = 180 - tilt
                shoulder_angles.append(tilt)

                # 4. Асимметрия таза
                hip_asymmetries.append(abs(lm[23].y - lm[24].y))

                # 5. Амплитуда ног (шпагат)
                leg_split = calculate_angle_3d(
                    [lm[25].x, lm[25].y, lm[25].z],
                    [lm[23].x, lm[23].y, lm[23].z],
                    [lm[24].x, lm[24].y, lm[24].z]
                )
                leg_splits.append(leg_split)

                # 6. Угол локтя (правый)
                elbow_angles.append(calculate_angle_3d(
                    [lm[12].x, lm[12].y, lm[12].z],
                    [lm[14].x, lm[14].y, lm[14].z],
                    [lm[16].x, lm[16].y, lm[16].z]
                ))

                # 7. Скрутка корпуса (разница углов плеч и таза)
                v_shoulders = [lm[12].x - lm[11].x, lm[12].z - lm[11].z]
                v_hips = [lm[24].x - lm[23].x, lm[24].z - lm[23].z]
                angle_shoulders = math.atan2(v_shoulders[1], v_shoulders[0])
                angle_hips = math.atan2(v_hips[1], v_hips[0])
                twist = abs(math.degrees(angle_shoulders - angle_hips))
                if twist > 180: twist = 360 - twist
                twists.append(twist)

                # 8. Симметрия рук (разница локтей)
                left_elbow = calculate_angle_3d(
                    [lm[11].x, lm[11].y, lm[11].z],
                    [lm[13].x, lm[13].y, lm[13].z],
                    [lm[15].x, lm[15].y, lm[15].z]
                )
                right_elbow = calculate_angle_3d(
                    [lm[12].x, lm[12].y, lm[12].z],
                    [lm[14].x, lm[14].y, lm[14].z],
                    [lm[16].x, lm[16].y, lm[16].z]
                )
                arm_asymmetries.append(abs(left_elbow - right_elbow))

    cap.release()

    if not y_coords:
        return {"error": "Человек не распознан на видео."}

    # Метрики тела
    y_arr = np.array(y_coords)
    y_inverted = 1.0 - y_arr
    height_px = np.max(y_inverted) - np.min(y_inverted)

    # Стабильность (разброс по X)
    x_arr = np.array(x_coords)
    sway = float(np.max(x_arr) - np.min(x_arr))

    dt = 1.0 / fps
    velocity = np.diff(y_inverted) / dt

    metrics_dict = {
        "Высота подъема ЦМ": float(height_px),
        "Макс. скорость ЦМ": float(np.max(velocity)),
        "Мин. угол колена (амортизация)": float(np.min(knee_angles)) if knee_angles else 0,
        "Макс. угол колена (выпрямление)": float(np.max(knee_angles)) if knee_angles else 0,
        "Средний наклон корпуса": float(np.mean(shoulder_angles)) if shoulder_angles else 0,
        "Асимметрия таза": float(np.mean(hip_asymmetries)) if hip_asymmetries else 0,
        "Амплитуда ног (шпагат)": float(np.max(leg_splits)) if leg_splits else 0,
        "Угол локтя": float(np.min(elbow_angles)) if elbow_angles else 180,
        "Колебания корпуса": sway,
        "Макс. скрутка корпуса": float(np.max(twists)) if twists else 0,
        "Асимметрия рук": float(np.mean(arm_asymmetries)) if arm_asymmetries else 0
    }

    metrics_dict["recommendations"] = generate_video_recommendations(metrics_dict, sport_type)
    return metrics_dict