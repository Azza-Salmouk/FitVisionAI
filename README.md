# FitVision AI

**AI-Powered Fitness Exercise Analysis Using Computer Vision**

FitVision AI is a desktop application that uses computer vision and pose estimation to analyze fitness exercises, count repetitions, and provide real-time feedback on exercise execution.

## Features

- **Real-time pose detection** using MediaPipe Pose Landmarker.
- **Webcam and video input** to analyze exercises.
- **Three supported exercises:**
  - Squats
  - Push-ups
  - Jumping Jacks
- **Repetition counting** based on joint angles, body position, and movement states.
- **Exercise feedback** to identify incomplete or incorrect movements.
- **Workout history** with session tracking.
- **Analytics dashboard** to review workout activity.
- **Local data persistence** using SQLite.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image and video processing |
| MediaPipe | Human pose estimation |
| NumPy | Numerical computations |
| CustomTkinter | Desktop graphical interface |
| Pillow | Image processing |
| SQLite | Local data storage |

## Architecture

```text
Webcam / Imported Video
          |
          v
    OpenCV Frames
          |
          v
  MediaPipe Pose Landmarker
          |
          v
    Body Landmarks
          |
          v
  Exercise Analyzers
  /       |         \
Squat   Push-up   Jumping Jacks
  \       |         /
          v
 Repetition Counting
   and Feedback
          |
          v
   SQLite Database
          |
          v
 Analytics and History
```

## Project Structure

```text
FitVisionAI/
│
├── models/
│   └── pose_landmarker_lite.task
│
├── data/
│   └── (local database created by the application)
│
├── app.py
├── main.py
├── pose_detector.py
├── pose_detection.py
├── angle_detection.py
├── angle_utils.py
├── squat_analyzer.py
├── pushup_analyzer.py
├── jumping_jacks_analyzer.py
├── database.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Azza-Salmouk/FitVisionAI.git
cd FitVisionAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

On Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python main.py
```

Make sure the MediaPipe model file is available at:

```text
models/pose_landmarker_lite.task
```

## How It Works

FitVision AI uses MediaPipe Pose Landmarker to detect body landmarks from video frames.

The application processes these landmarks to calculate joint angles and identify exercise positions.

Each exercise has a dedicated analyzer that applies movement thresholds and temporal validation to count repetitions and provide feedback.

## Limitations

- The application is designed to analyze one person at a time.
- Results depend on camera positioning, visibility, and lighting conditions.
- Movement analysis uses 2D image coordinates and predefined thresholds.
- The application is a fitness assistance tool, not a medical diagnostic system.
- Exercise thresholds are heuristic and have not been clinically validated.

## Future Improvements

- Support for additional exercises.
- More robust movement analysis across different camera angles.
- Quantitative evaluation using annotated test videos.
- Personalized feedback and workout recommendations.
- Improved exercise performance analytics.

## Author

**Azza Salmouk**

Software Engineering Student

[GitHub](https://github.com/Azza-Salmouk)