
from squat_analyzer import SquatAnalyzer


class Landmark:
    def __init__(self, x, y, visibility=1.0):
        self.x = x
        self.y = y
        self.visibility = visibility


def create_test_landmarks(angle_type):

    landmarks = [Landmark(0, 0) for _ in range(33)]

    if angle_type == "UP":
        landmarks[23] = Landmark(0.5, 0.2)
        landmarks[25] = Landmark(0.5, 0.5)
        landmarks[27] = Landmark(0.5, 0.8)

    elif angle_type == "DOWN":
        landmarks[23] = Landmark(0.5, 0.2)
        landmarks[25] = Landmark(0.5, 0.5)
        landmarks[27] = Landmark(0.8, 0.5)

    return landmarks


analyzer = SquatAnalyzer()

# Test 1: Standing position
for _ in range(5):
    result = analyzer.analyze(
        create_test_landmarks("UP"), 640, 480
    )

assert result["stage"] == "UP"
assert result["counter"] == 0

print("Test 1 passed: Standing position")

# Test 2: Brief movement should not count
for _ in range(2):
    result = analyzer.analyze(
        create_test_landmarks("DOWN"), 640, 480
    )

assert result["stage"] == "UP"
assert result["counter"] == 0

print("Test 2 passed: Brief movement rejected")

# Test 3: Sustained squat position
for _ in range(10):
    result = analyzer.analyze(
        create_test_landmarks("DOWN"), 640, 480
    )

assert result["stage"] == "DOWN"
assert result["counter"] == 0

print("Test 3 passed: Squat position detected")

# Test 4: Return to standing
for _ in range(5):
    result = analyzer.analyze(
        create_test_landmarks("UP"), 640, 480
    )

assert result["stage"] == "UP"
assert result["counter"] == 1

print("Test 4 passed: Squat counted")

# Test 5: Reset
analyzer.reset()

assert analyzer.counter == 0
assert analyzer.stage == "UP"

print("Test 5 passed: Reset")

print("\nAll 5 tests passed successfully!")
