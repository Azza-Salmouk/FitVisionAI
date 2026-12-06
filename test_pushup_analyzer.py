
from types import SimpleNamespace
from pushup_analyzer import PushupAnalyzer


def create_landmarks(elbow_x, hip_y=0.50):
    landmarks = [
        SimpleNamespace(x=0.5, y=0.5, visibility=1.0)
        for _ in range(33)
    ]

    # Left arm
    landmarks[11] = SimpleNamespace(x=0.30, y=0.30, visibility=1.0)
    landmarks[13] = SimpleNamespace(x=elbow_x, y=0.50, visibility=1.0)
    landmarks[15] = SimpleNamespace(x=0.30, y=0.70, visibility=1.0)

    # Body alignment
    landmarks[23] = SimpleNamespace(x=0.55, y=hip_y, visibility=1.0)
    landmarks[27] = SimpleNamespace(x=0.80, y=0.70, visibility=1.0)

    return landmarks


def feed(analyzer, elbow_x, hip_y=0.50, frames=5):
    result = None

    for _ in range(frames):
        result = analyzer.analyze(
            create_landmarks(elbow_x, hip_y),
            640,
            480,
        )

    return result


# Test 1: Initial UP position
analyzer = PushupAnalyzer()

feed(analyzer, 0.30)

assert analyzer.counter == 0
assert analyzer.total_attempts == 0

print("Test 1 passed: Initial UP position")


# Test 2: Shallow push-up must not be counted
feed(analyzer, 0.40)
feed(analyzer, 0.30)

assert analyzer.counter == 0
assert analyzer.incorrect_counter == 1

print("Test 2 passed: Shallow push-up rejected")


# Test 3: Correct push-up
analyzer.reset()

feed(analyzer, 0.30)
feed(analyzer, 0.50)
feed(analyzer, 0.30)

assert analyzer.counter == 1
assert analyzer.incorrect_counter == 0

print("Test 3 passed: Correct push-up counted")


# Test 4: Incorrect body alignment
analyzer.reset()

feed(analyzer, 0.30)
feed(analyzer, 0.50, hip_y=0.80)
feed(analyzer, 0.30, hip_y=0.80)

assert analyzer.counter == 0
assert analyzer.incorrect_counter == 1

print("Test 4 passed: Incorrect body alignment rejected")


# Test 5: Reset
analyzer.reset()

assert analyzer.counter == 0
assert analyzer.incorrect_counter == 0
assert analyzer.total_attempts == 0

print("Test 5 passed: Reset")


print("\nAll 5 push-up tests passed successfully!")
