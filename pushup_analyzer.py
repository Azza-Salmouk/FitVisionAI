
from collections import deque
from angle_utils import calculate_angle


class PushupAnalyzer:
    """
    Analyzes push-ups using elbow flexion and body alignment.

    A correct repetition requires:
    1. Sufficient elbow flexion during the descent.
    2. Acceptable shoulder-hip-ankle alignment.
    3. A return to the starting position.
    """

    def __init__(self):
        self.counter = 0
        self.incorrect_counter = 0
        self.total_attempts = 0

        self.stage = "UP"

        self.angle_history = deque(maxlen=5)
        self.alignment_history = deque(maxlen=5)

        self.angle = 0.0
        self.alignment_angle = 0.0

        self.feedback = "Move into camera view"
        self.feedback_type = "info"
        self.feedback_frames = 0

        # Elbow angle thresholds
        self.down_threshold = 95.0
        self.up_threshold = 155.0
        self.attempt_threshold = 140.0

        # Body alignment threshold
        self.alignment_threshold = 150.0

        self.min_down_frames = 3
        self.down_frames = 0

        self.attempt_started = False
        self.valid_depth_reached = False
        self.valid_form_reached = False

        self.minimum_attempt_angle = 180.0
        self.last_rep_valid = None

    def _set_feedback(self, message, kind="info", frames=0):
        self.feedback = message
        self.feedback_type = kind
        self.feedback_frames = frames

    def _finish_attempt(self):
        """Finalize a push-up when the user returns to the UP position."""

        self.total_attempts += 1

        if self.valid_depth_reached and self.valid_form_reached:
            self.counter += 1
            self.last_rep_valid = True

            self._set_feedback(
                "CORRECT PUSH-UP - Excellent form!",
                "success",
                25,
            )

        else:
            self.incorrect_counter += 1
            self.last_rep_valid = False

            if not self.valid_depth_reached:
                message = "ERROR: Push-up too shallow - lower your body"
            else:
                message = "ERROR: Keep your body aligned"

            self._set_feedback(message, "error", 45)

        self.attempt_started = False
        self.valid_depth_reached = False
        self.valid_form_reached = False

        self.minimum_attempt_angle = 180.0
        self.down_frames = 0
        self.stage = "UP"

    def analyze(self, landmarks, width, height):

        if landmarks is None or len(landmarks) < 29:
            self.down_frames = 0
            self._set_feedback("Move into camera view", "info")
            return self.get_results()

        # Select the side with the best visible landmarks.
        try:
            left_visibility = min(
                landmarks[11].visibility,
                landmarks[13].visibility,
                landmarks[15].visibility,
                landmarks[23].visibility,
                landmarks[27].visibility,
            )

            right_visibility = min(
                landmarks[12].visibility,
                landmarks[14].visibility,
                landmarks[16].visibility,
                landmarks[24].visibility,
                landmarks[28].visibility,
            )

        except (AttributeError, IndexError, TypeError):
            self._set_feedback(
                "Pose landmarks are not available",
                "error",
            )
            return self.get_results()

        if max(left_visibility, right_visibility) < 0.5:
            self.down_frames = 0
            self._set_feedback(
                "ERROR: Keep your body visible",
                "error",
            )
            return self.get_results()

        if left_visibility >= right_visibility:
            shoulder_index = 11
            elbow_index = 13
            wrist_index = 15
            hip_index = 23
            ankle_index = 27
        else:
            shoulder_index = 12
            elbow_index = 14
            wrist_index = 16
            hip_index = 24
            ankle_index = 28

        shoulder = landmarks[shoulder_index]
        elbow = landmarks[elbow_index]
        wrist = landmarks[wrist_index]
        hip = landmarks[hip_index]
        ankle = landmarks[ankle_index]

        # Convert normalized coordinates into image coordinates.
        shoulder_point = (shoulder.x * width, shoulder.y * height)
        elbow_point = (elbow.x * width, elbow.y * height)
        wrist_point = (wrist.x * width, wrist.y * height)

        hip_point = (hip.x * width, hip.y * height)
        ankle_point = (ankle.x * width, ankle.y * height)

        # Calculate elbow flexion.
        current_angle = calculate_angle(
            shoulder_point,
            elbow_point,
            wrist_point,
        )

        # Calculate body alignment.
        current_alignment = calculate_angle(
            shoulder_point,
            hip_point,
            ankle_point,
        )

        self.angle_history.append(current_angle)
        self.alignment_history.append(current_alignment)

        self.angle = sum(self.angle_history) / len(self.angle_history)
        self.alignment_angle = (
            sum(self.alignment_history) / len(self.alignment_history)
        )

        # Detect the beginning of a repetition.
        if not self.attempt_started and self.angle < self.attempt_threshold:
            self.attempt_started = True
            self.minimum_attempt_angle = self.angle
            self.valid_depth_reached = False
            self.valid_form_reached = False
            self.down_frames = 0

        if self.attempt_started:
            self.minimum_attempt_angle = min(
                self.minimum_attempt_angle,
                self.angle,
            )

        # Check sufficient elbow flexion and body alignment.
        if self.attempt_started and not self.valid_depth_reached:

            if self.angle <= self.down_threshold:
                self.down_frames += 1

                if self.down_frames >= self.min_down_frames:
                    self.valid_depth_reached = True
                    self.stage = "DOWN"

            else:
                self.down_frames = 0

        # A valid bottom position must also have good body alignment.
        if (
            self.attempt_started
            and self.valid_depth_reached
            and self.alignment_angle >= self.alignment_threshold
        ):
            self.valid_form_reached = True

        # Finish the repetition when the arms return to the UP position.
        if self.attempt_started and self.angle >= self.up_threshold:
            self._finish_attempt()

        # Live feedback.
        if self.feedback_frames > 0:
            self.feedback_frames -= 1

        elif self.attempt_started:

            if not self.valid_depth_reached:
                self._set_feedback(
                    "GO LOWER - Bend your elbows more",
                    "warning",
                )

            elif self.alignment_angle < self.alignment_threshold:
                self._set_feedback(
                    "KEEP YOUR BODY STRAIGHT",
                    "warning",
                )

            else:
                self._set_feedback(
                    "GOOD FORM - Push back up",
                    "success",
                )

        elif self.angle >= self.up_threshold:
            self._set_feedback(
                "UP POSITION - Start your push-up",
                "info",
            )

        else:
            self._set_feedback(
                "Prepare for your push-up",
                "info",
            )

        return self.get_results()

    def get_results(self):
        return {
            "counter": self.counter,
            "incorrect_counter": self.incorrect_counter,
            "total_attempts": self.total_attempts,
            "stage": self.stage,
            "angle": self.angle,
            "alignment_angle": self.alignment_angle,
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
        self.alignment_history.clear()

        self.angle = 0.0
        self.alignment_angle = 0.0

        self.down_frames = 0
        self.attempt_started = False
        self.valid_depth_reached = False
        self.valid_form_reached = False

        self.minimum_attempt_angle = 180.0
        self.last_rep_valid = None
        self.feedback_frames = 0

        self._set_feedback("Move into camera view", "info")
