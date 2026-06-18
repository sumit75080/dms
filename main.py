# Import libraries
from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/classify/train/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Set webcam size
cap.set(3, 640)
cap.set(4, 500)

# Rectangle coordinates
pt1 = (40, 40)
pt2 = (600, 460)

# Colors
green = (0, 255, 0)
red = (0, 0, 255)

# Run only 100 frames instead of infinite loop
frame_count = 0
max_frames = 100

while frame_count < max_frames:

    # Read frame
    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        break

    # Predict
    results = model(frame, verbose=False)

    # Get predicted class
    probs = results[0].probs.top1

    # Draw rectangle
    if probs == 1:
        cv2.rectangle(frame, pt1, pt2, red, 10)
        label = "Class 1"

    else:
        cv2.rectangle(frame, pt1, pt2, green, 10)
        label = "Class 0"

    # Show prediction text
    cv2.putText(
        frame,
        label,
        (50, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # Print prediction
    print("Prediction:", probs)

    # Show webcam
    cv2.imshow("Prediction Window", frame)

    # Increase frame count
    frame_count += 1

    # Press q to stop manually
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()