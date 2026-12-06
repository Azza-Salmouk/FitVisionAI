
import cv2
import mediapipe as mp
import numpy as np
import math

# ---------------------------------
# 1. Function to calculate an angle
# ---------------------------------

def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.arccos(cosine_angle)

    return np.degrees(angle)


# ---------------------------------
# 2. Configure MediaPipe
# ---------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/pose_landmarker_lite.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

# ---------------------------------
# 3. Open webcam
# ---------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam.")
    exit()

frame_index = 0

# ---------------------------------
# 4. Start pose detection
# ---------------------------------

with PoseLandmarker.create_from_options(options) as landmarker:

    print("FitVision AI - Knee Angle Detection")
    print("Press Q to quit.")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = frame_index * 33
        frame_index += 1

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            # Left hip, knee and ankle
            hip = landmarks[23]
            knee = landmarks[25]
            ankle = landmarks[27]

            if min(
                hip.visibility,
                knee.visibility,
                ankle.visibility
            ) > 0.5:

                # Extract normalized coordinates
                hip_point = [hip.x, hip.y]
                knee_point = [knee.x, knee.y]
                ankle_point = [ankle.x, ankle.y]

                # Calculate knee angle
                angle = calculate_angle(
                    hip_point,
                    knee_point,
                    ankle_point
                )

                # Display angle
                knee_x = int(knee.x * width)
                knee_y = int(knee.y * height)

                cv2.putText(
                    frame,
                    f"Knee Angle: {int(angle)} deg",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (knee_x, knee_y),
                    8,
                    (0, 0, 255),
                    -1
                )

        cv2.imshow(
            "FitVision AI - Knee Angle",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("Angle detection stopped.")
