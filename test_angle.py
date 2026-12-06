
from angle_utils import calculate_angle

# Test 1: Straight angle
angle1 = calculate_angle(
    (0, 0),
    (1, 0),
    (2, 0)
)

# Test 2: Right angle
angle2 = calculate_angle(
    (1, 0),
    (0, 0),
    (0, 1)
)

# Test 3: Acute angle
angle3 = calculate_angle(
    (1, 1),
    (0, 0),
    (1, 0)
)

print("Test 1 - Straight angle:", angle1)
print("Test 2 - Right angle:", angle2)
print("Test 3 - Acute angle:", angle3)

assert abs(angle1 - 180) < 0.01
assert abs(angle2 - 90) < 0.01
assert abs(angle3 - 45) < 0.01

print("\nAll tests passed successfully!")
