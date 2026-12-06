
import cv2

# 1. Access the webcam
cap = cv2.VideoCapture(0)

# 2. Check if the webcam is available
if not cap.isOpened():
    print("Error: Cannot access the webcam.")
    exit()

print("Webcam successfully opened!")
print("Press Q to quit.")

# 3. Capture frames continuously
while True:
    ret, frame = cap.read()

    # Check if a frame was captured
    if not ret:
        print("Error: Cannot read frame.")
        break

    # 4. Display the captured frame
    cv2.imshow("FitVision AI - Webcam Test", frame)

    # 5. Quit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 6. Release resources
cap.release()
cv2.destroyAllWindows()

print("Webcam closed successfully.")
