
import cv2
from pose_detector import PoseDetector

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam")

detector = PoseDetector()

print("Pose detector test started.")
print("Press Q to quit.")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Cannot read webcam frame.")
            break

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        landmarks = detector.detect_pose(rgb_frame)

        if landmarks is not None:

            print("Pose detected:", len(landmarks), "landmarks")

            height, width, _ = frame.shape

            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

        cv2.imshow("FitVision AI - Pose Detector Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()

print("Test completed.")
