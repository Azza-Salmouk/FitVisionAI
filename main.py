
import cv2

from pose_detector import PoseDetector
from squat_analyzer import SquatAnalyzer


def draw_pose(frame, landmarks):

    height, width, _ = frame.shape

    connections = [
        (11, 12),
        (11, 13), (13, 15),
        (12, 14), (14, 16),
        (11, 23), (12, 24),
        (23, 24),
        (23, 25), (25, 27),
        (24, 26), (26, 28),
        (27, 29), (29, 31),
        (28, 30), (30, 32)
    ]

    # Draw skeleton connections
    for start, end in connections:

        point_a = landmarks[start]
        point_b = landmarks[end]

        if (
            point_a.visibility > 0.5
            and point_b.visibility > 0.5
        ):

            x1 = int(point_a.x * width)
            y1 = int(point_a.y * height)

            x2 = int(point_b.x * width)
            y2 = int(point_b.y * height)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

    # Draw landmarks
    for landmark in landmarks:

        if landmark.visibility > 0.5:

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


def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access webcam.")
        return

    detector = PoseDetector()
    analyzer = SquatAnalyzer()

    print("================================")
    print("       FITVISION AI")
    print("================================")
    print("Press R to reset the counter.")
    print("Press Q to quit.")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Error: Cannot read frame.")
                break

            height, width, _ = frame.shape

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Detect body pose
            landmarks = detector.detect_pose(rgb_frame)

            # Analyze squat movement
            results = analyzer.analyze(
                landmarks,
                width,
                height
            )

            # Draw skeleton
            if landmarks is not None:
                draw_pose(frame, landmarks)

            # Display squat angle
            cv2.putText(
                frame,
                f"Knee Angle: {int(results['angle'])}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # Display counter
            cv2.putText(
                frame,
                f"Squats: {results['counter']}",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Display movement stage
            cv2.putText(
                frame,
                f"Stage: {results['stage']}",
                (30, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # Display feedback
            cv2.putText(
                frame,
                f"Feedback: {results['feedback']}",
                (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Display application name
            cv2.putText(
                frame,
                "FITVISION AI",
                (width - 230, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "FitVision AI - Smart Squat Coach",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("r"):
                analyzer.reset()
                print("Squat counter reset.")

    finally:

        cap.release()
        detector.close()
        cv2.destroyAllWindows()

        print("\nFitVision AI stopped.")
        print(
            "Total squats detected:",
            analyzer.counter
        )


if __name__ == "__main__":
    main()
