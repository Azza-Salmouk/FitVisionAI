
import mediapipe as mp


class PoseDetector:

    def __init__(self, model_path="models/pose_landmarker_lite.task"):

        self.BaseOptions = mp.tasks.BaseOptions
        self.PoseLandmarker = mp.tasks.vision.PoseLandmarker
        self.PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        self.RunningMode = mp.tasks.vision.RunningMode

        options = self.PoseLandmarkerOptions(
            base_options=self.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=self.RunningMode.VIDEO,
            num_poses=1
        )

        self.landmarker = self.PoseLandmarker.create_from_options(
            options
        )

        self.frame_index = 0

    
    def detect_pose(self, frame, timestamp_ms=None):

        rgb_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame
        )

        if timestamp_ms is None:
            timestamp_ms = self.frame_index * 33

        self.frame_index += 1

        results = self.landmarker.detect_for_video(
            rgb_image,
            timestamp_ms
        )

        if results.pose_landmarks:
            return results.pose_landmarks[0]

        return None


    def close(self):
        self.landmarker.close()
