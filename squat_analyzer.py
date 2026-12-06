from collections import deque
from angle_utils import calculate_angle


class SquatAnalyzer:
    """Counts only squats that reach the configured depth threshold.

    A completed movement that returns to standing without reaching the
    minimum depth is recorded as an incorrect attempt and is NOT counted
    in `counter`.
    """

    def __init__(self):
        self.counter = 0                 # Correct squats only
        self.incorrect_counter = 0       # Completed but too-shallow attempts
        self.total_attempts = 0
        self.stage = "UP"

        self.angle_history = deque(maxlen=5)
        self.angle = 0.0
        self.feedback = "Move into camera view"
        self.feedback_type = "info"

        # Knee-angle thresholds (2D image angle; best measured from side view)
        self.down_threshold = 115.0
        self.up_threshold = 155.0
        self.attempt_threshold = 145.0

        self.min_down_frames = 3
        self.down_frames = 0
        self.attempt_started = False
        self.valid_depth_reached = False
        self.minimum_attempt_angle = 180.0
        self.feedback_frames = 0
        self.last_rep_valid = None

    def _set_feedback(self, message, kind="info", frames=0):
        self.feedback = message
        self.feedback_type = kind
        self.feedback_frames = frames

    def _finish_attempt(self):
        """Finalize one descent-return cycle."""
        self.total_attempts += 1

        if self.valid_depth_reached:
            self.counter += 1
            self.last_rep_valid = True
            self._set_feedback("CORRECT SQUAT - Good depth!", "success", 25)
        else:
            self.incorrect_counter += 1
            self.last_rep_valid = False
            self._set_feedback(
                "ERROR: Squat too shallow - bend your knees more",
                "error",
                45,
            )

        self.attempt_started = False
        self.valid_depth_reached = False
        self.minimum_attempt_angle = 180.0
        self.down_frames = 0
        self.stage = "UP"

    def analyze(self, landmarks, width, height):
        if landmarks is None or len(landmarks) < 29:
            self.down_frames = 0
            self._set_feedback("Move into camera view", "info")
            return self.get_results()

        # Select the leg with the best visible hip-knee-ankle landmarks.
        try:
            left_visibility = min(
                landmarks[23].visibility,
                landmarks[25].visibility,
                landmarks[27].visibility,
            )
            right_visibility = min(
                landmarks[24].visibility,
                landmarks[26].visibility,
                landmarks[28].visibility,
            )
        except (AttributeError, IndexError, TypeError):
            self._set_feedback("Pose landmarks are not available", "error")
            return self.get_results()

        if max(left_visibility, right_visibility) < 0.5:
            self.down_frames = 0
            self._set_feedback("ERROR: Keep your hip, knee and ankle visible", "error")
            return self.get_results()

        if left_visibility >= right_visibility:
            hip_index, knee_index, ankle_index = 23, 25, 27
        else:
            hip_index, knee_index, ankle_index = 24, 26, 28

        hip = landmarks[hip_index]
        knee = landmarks[knee_index]
        ankle = landmarks[ankle_index]

        hip_point = (hip.x * width, hip.y * height)
        knee_point = (knee.x * width, knee.y * height)
        ankle_point = (ankle.x * width, ankle.y * height)

        current_angle = calculate_angle(hip_point, knee_point, ankle_point)
        self.angle_history.append(current_angle)
        self.angle = sum(self.angle_history) / len(self.angle_history)

        # Detect the start of a repetition and remember its deepest angle.
        if not self.attempt_started and self.angle < self.attempt_threshold:
            self.attempt_started = True
            self.minimum_attempt_angle = self.angle
            self.valid_depth_reached = False
            self.down_frames = 0

        if self.attempt_started:
            self.minimum_attempt_angle = min(self.minimum_attempt_angle, self.angle)

        # Require several consecutive frames below the depth threshold.
        if self.attempt_started and not self.valid_depth_reached:
            if self.angle <= self.down_threshold:
                self.down_frames += 1
                if self.down_frames >= self.min_down_frames:
                    self.valid_depth_reached = True
                    self.stage = "DOWN"
            else:
                self.down_frames = 0

        # A repetition ends when the user returns to a standing angle.
        if self.attempt_started and self.angle >= self.up_threshold:
            self._finish_attempt()

        # Live coaching feedback, unless a completed-rep message is being held.
        if self.feedback_frames > 0:
            self.feedback_frames -= 1
        elif self.attempt_started:
            if self.valid_depth_reached:
                self._set_feedback("GOOD DEPTH - Return to standing", "success")
            else:
                self._set_feedback("GO LOWER - Squat depth not reached", "warning")
        elif self.angle >= self.up_threshold:
            self._set_feedback("Stand straight", "info")
        else:
            self._set_feedback("Prepare for your squat", "info")

        return self.get_results()

    def get_results(self):
        return {
            "counter": self.counter,
            "incorrect_counter": self.incorrect_counter,
            "total_attempts": self.total_attempts,
            "stage": self.stage,
            "angle": self.angle,
            "feedback": self.feedback,
            "feedback_type": self.feedback_type,
            "last_rep_valid": self.last_rep_valid,
        }

    def reset(self):
        self.counter = 0
        self.incorrect_counter = 0
        self.total_attempts = 0
        self.stage = "UP"
        self.angle_history.clear()
        self.angle = 0.0
        self.down_frames = 0
        self.attempt_started = False
        self.valid_depth_reached = False
        self.minimum_attempt_angle = 180.0
        self.feedback_frames = 0
        self.last_rep_valid = None
        self._set_feedback("Move into camera view", "info")
