
import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# ==========================================
# 1. CONFIGURATION DU MODELE MEDIAPIPE
# ==========================================

MODEL_PATH = "models/pose_landmarker_lite.task"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

# ==========================================
# 2. FONCTION DE CALCUL DE L'ANGLE
# ==========================================

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return 0

    cosine_angle = np.dot(ba, bc) / denominator
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.arccos(cosine_angle)

    return np.degrees(angle)


# ==========================================
# 3. INITIALISATION
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access the webcam.")
    exit()

counter = 0
stage = "UP"

angle_history = deque(maxlen=5)

feedback = "Move into camera view"
frame_index = 0

print("FitVision AI started!")
print("Press Q to quit.")

# ==========================================
# 4. DETECTION ET ANALYSE
# ==========================================

with PoseLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Error: Cannot read frame.")
            break

        height, width, _ = frame.shape

        # Conversion BGR vers RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = frame_index * 33
        frame_index += 1

        # Detection du corps
        results = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # ==================================
        # 5. TRAITEMENT DES LANDMARKS
        # ==================================

        if results.pose_landmarks:

            landmarks = results.pose_landmarks[0]

            # Points du cote gauche du corps
            hip = landmarks[23]
            knee = landmarks[25]
            ankle = landmarks[27]

            # Verification de la visibilite
            if (
                hip.visibility > 0.5
                and knee.visibility > 0.5
                and ankle.visibility > 0.5
            ):

                # Coordonnees en pixels
                hip_point = (
                    hip.x * width,
                    hip.y * height
                )

                knee_point = (
                    knee.x * width,
                    knee.y * height
                )

                ankle_point = (
                    ankle.x * width,
                    ankle.y * height
                )

                # Calcul de l'angle du genou
                angle = calculate_angle(
                    hip_point,
                    knee_point,
                    ankle_point
                )

                # Lissage des angles
                angle_history.append(angle)

                smooth_angle = (
                    sum(angle_history) / len(angle_history)
                )

                # ==================================
                # 6. COMPTEUR DE SQUATS
                # ==================================

                if smooth_angle > 160:

                    if stage == "DOWN":
                        counter += 1

                    stage = "UP"

                elif smooth_angle < 100:

                    stage = "DOWN"

                # ==================================
                # 7. FEEDBACK EN TEMPS REEL
                # ==================================

                if smooth_angle > 160:
                    feedback = "Stand straight"

                elif smooth_angle < 100:
                    feedback = "Good squat depth"

                else:
                    feedback = "Go a little lower"

                # Affichage de l'angle
                cv2.putText(
                    frame,
                    f"Knee Angle: {int(smooth_angle)}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

            else:
                feedback = "Keep your legs visible"

        else:
            feedback = "Move into camera view"

        # ==================================
        # 8. AFFICHAGE DES INFORMATIONS
        # ==================================

        cv2.putText(
            frame,
            f"Squats: {counter}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Stage: {stage}",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Feedback: {feedback}",
            (30, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Affichage de la video
        cv2.imshow("FitVision AI - Squat Coach", frame)

        # Quitter avec Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# ==========================================
# 9. LIBERATION DES RESSOURCES
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("\nFitVision AI stopped.")
print("Total squats detected:", counter)
