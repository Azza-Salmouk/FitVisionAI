import math


class JumpingJacksAnalyzer:
    """
    Counts front-facing jumping jacks from MediaPipe Pose landmarks.

    A repetition is counted only after:
      1. The user starts from the closed position.
      2. Both arms and both legs reach the open position.
      3. The user returns to the closed position.

    Coordinates are MediaPipe normalized landmark coordinates.
    """

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28

    def __init__(self):
        self.min_frames = 3
        self.open_feet_ratio = 1.45
        self.closed_feet_ratio = 1.15
        self.wrist_height_threshold = 0.08
        self.visibility_threshold = 0.5
        self.reset()

    def reset(self):
        self.counter = 0
        self.incorrect_counter = 0
        self.total_attempts = 0

        self.stage = "CLOSED"
        self.angle = 0.0
        self.feedback = "Stand straight with arms down"
        self.feedback_type = "info"
        self.last_rep_valid = False

        self.open_frames = 0
        self.closed_frames = 0
        self._attempt_started = False

    def _point(self, landmarks, index):
        try:
            point = landmarks[index]
            visibility = getattr(point, "visibility", 1.0)
            if visibility < self.visibility_threshold:
                return None
            return (float(point.x), float(point.y))
        except (IndexError, AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _distance(point_a, point_b):
        return math.hypot(
            point_a[0] - point_b[0],
            point_a[1] - point_b[1]
        )

    @staticmethod
    def _angle(point_a, point_b, point_c):
        # Angle ABC, in degrees.
        ba = (point_a[0] - point_b[0], point_a[1] - point_b[1])
        bc = (point_c[0] - point_b[0], point_c[1] - point_b[1])

        magnitude_ba = math.hypot(*ba)
        magnitude_bc = math.hypot(*bc)

        if magnitude_ba == 0 or magnitude_bc == 0:
            return 0.0

        cosine = (
            ba[0] * bc[0] + ba[1] * bc[1]
        ) / (magnitude_ba * magnitude_bc)

        cosine = max(-1.0, min(1.0, cosine))
        return math.degrees(math.acos(cosine))

    def analyze(self, landmarks, width, height):
        self.last_rep_valid = False

        if landmarks is None or len(landmarks) <= self.RIGHT_ANKLE:
            self.feedback = "Move into camera view"
            self.feedback_type = "warning"
            return self._results()

        left_shoulder = self._point(landmarks, self.LEFT_SHOULDER)
        right_shoulder = self._point(landmarks, self.RIGHT_SHOULDER)
        left_elbow = self._point(landmarks, self.LEFT_ELBOW)
        right_elbow = self._point(landmarks, self.RIGHT_ELBOW)
        left_wrist = self._point(landmarks, self.LEFT_WRIST)
        right_wrist = self._point(landmarks, self.RIGHT_WRIST)
        left_ankle = self._point(landmarks, self.LEFT_ANKLE)
        right_ankle = self._point(landmarks, self.RIGHT_ANKLE)

        required_points = (
            left_shoulder, right_shoulder,
            left_wrist, right_wrist,
            left_ankle, right_ankle
        )

        if any(point is None for point in required_points):
            self.feedback = "Keep shoulders, wrists and ankles visible"
            self.feedback_type = "warning"
            return self._results()

        shoulder_center_y = (
            left_shoulder[1] + right_shoulder[1]
        ) / 2.0

        shoulder_width = self._distance(
            left_shoulder, right_shoulder
        )

        if shoulder_width < 0.01:
            self.feedback = "Face the camera with your full body visible"
            self.feedback_type = "warning"
            return self._results()

        # Both wrists must rise clearly above shoulder level.
        arms_raised = (
            left_wrist[1] < shoulder_center_y - self.wrist_height_threshold
            and right_wrist[1] < shoulder_center_y - self.wrist_height_threshold
        )

        # Both wrists must return below shoulder level.
        arms_lowered = (
            left_wrist[1] > shoulder_center_y + self.wrist_height_threshold
            and right_wrist[1] > shoulder_center_y + self.wrist_height_threshold
        )

        # Normalize ankle distance by shoulder width to reduce scale sensitivity.
        feet_ratio = (
            self._distance(left_ankle, right_ankle) / shoulder_width
        )

        legs_open = feet_ratio >= self.open_feet_ratio
        legs_closed = feet_ratio <= self.closed_feet_ratio

        # Average elbow angle is displayed as a useful arm-position indicator.
        if left_elbow is not None and right_elbow is not None:
            left_angle = self._angle(
                left_shoulder, left_elbow, left_wrist
            )
            right_angle = self._angle(
                right_shoulder, right_elbow, right_wrist
            )
            self.angle = (left_angle + right_angle) / 2.0

        is_open_position = arms_raised and legs_open
        is_closed_position = arms_lowered and legs_closed

        # Consecutive-frame filtering prevents one-frame false detections.
        self.open_frames = (
            self.open_frames + 1 if is_open_position else 0
        )
        self.closed_frames = (
            self.closed_frames + 1 if is_closed_position else 0
        )

        if self.stage == "CLOSED":
            if is_closed_position:
                self.feedback = "Ready: jump and raise both arms"
                self.feedback_type = "info"
            else:
                if not self._attempt_started:
                    self.total_attempts += 1
                    self._attempt_started = True

                self.stage = "TRANSITION"
                self.feedback, self.feedback_type = self._transition_feedback(
                    arms_raised, legs_open
                )

        elif self.stage == "TRANSITION":
            if self.open_frames >= self.min_frames:
                self.stage = "OPEN"
                self.feedback = "Good! Bring your arms and feet back"
                self.feedback_type = "success"

            elif self.closed_frames >= self.min_frames:
                self.incorrect_counter += 1
                self.stage = "CLOSED"
                self._attempt_started = False
                self.feedback = "Open arms and legs together"
                self.feedback_type = "error"

            else:
                self.feedback, self.feedback_type = self._transition_feedback(
                    arms_raised, legs_open
                )

        elif self.stage == "OPEN":
            if self.closed_frames >= self.min_frames:
                self.counter += 1
                self.last_rep_valid = True
                self.stage = "CLOSED"
                self._attempt_started = False
                self.feedback = "Excellent! Repetition completed"
                self.feedback_type = "success"
            else:
                if arms_lowered and not legs_closed:
                    self.feedback = "Bring your feet closer together"
                    self.feedback_type = "warning"
                elif legs_closed and not arms_lowered:
                    self.feedback = "Lower both arms"
                    self.feedback_type = "warning"
                else:
                    self.feedback = "Return to the starting position"
                    self.feedback_type = "info"

        return self._results()

    @staticmethod
    def _transition_feedback(arms_raised, legs_open):
        if arms_raised and not legs_open:
            return "Spread your legs wider", "warning"
        if legs_open and not arms_raised:
            return "Raise both arms above your head", "warning"
        return "Continue the jumping jack", "info"

    def _results(self):
        return {
            "counter": self.counter,
            "incorrect_counter": self.incorrect_counter,
            "total_attempts": self.total_attempts,
            "stage": self.stage,
            "angle": self.angle,
            "feedback": self.feedback,
            "feedback_type": self.feedback_type,
            "last_rep_valid": self.last_rep_valid
        }
