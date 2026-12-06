
import cv2
import mediapipe as mp

# 1. Configure MediaPipe Pose Landmarker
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

# 2. Define skeleton connections
connections = [
    (11, 12),  # Shoulders
    (11, 13), (13, 15),  # Left arm
    (12, 14), (14, 16),  # Right arm
    (11, 23), (12, 24),  # Torso
    (23, 24),  # Hips
    (23, 25), (25, 27),  # Left leg
    (24, 26), (26, 28),  # Right leg
    (27, 29), (29, 31),  # Left foot
    (28, 30), (30, 32)   # Right foot
]

# 3. Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam.")
    exit()

frame_index = 0

# 4. Start pose detection
with PoseLandmarker.create_from_options(options) as landmarker:

    print("FitVision AI - Skeleton Detection started!")
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read frame.")
            break

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate increasing timestamps
        timestamp = frame_index * 33
        frame_index += 1

        # Detect pose
        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        if result.pose_landmarks:

            for pose_landmarks in result.pose_landmarks:

                # 5. Draw skeleton connections
                for start_idx, end_idx in connections:

                    start = pose_landmarks[start_idx]
                    end = pose_landmarks[end_idx]

                    if start.visibility > 0.5 and end.visibility > 0.5:

                        x1 = int(start.x * width)
                        y1 = int(start.y * height)

                        x2 = int(end.x * width)
                        y2 = int(end.y * height)

                        cv2.line(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (255, 0, 0),
                            3
                        )

                # 6. Draw body landmarks
                for landmark in pose_landmarks:

                    if landmark.visibility > 0.5:

                        x = int(landmark.x * width)
                        y = int(landmark.y * height)

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 255, 0),
                            -1
                        )

        cv2.imshow("FitVision AI - Human Skeleton", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# 7. Release resources
cap.release()
cv2.destroyAllWindows()

print("Skeleton detection stopped.")
