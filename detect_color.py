import cv2
import numpy as np

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open built-in camera.")
    raise SystemExit

def color_pixel_count(hsv, lower, upper):
    mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
    return cv2.countNonZero(mask)

while True:
    success, frame = camera.read()

    if not success:
        break

    height, width = frame.shape[:2]

    # Central inspection area: keep one card inside this box.
    x1, x2 = int(width * 0.25), int(width * 0.75)
    y1, y2 = int(height * 0.20), int(height * 0.85)
    roi = frame[y1:y2, x1:x2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # HSV ranges for standard Uno card colors.
    red = (
        color_pixel_count(hsv, (0, 80, 60), (10, 255, 255)) +
        color_pixel_count(hsv, (170, 80, 60), (179, 255, 255))
    )
    yellow = color_pixel_count(hsv, (18, 80, 80), (38, 255, 255))
    green = color_pixel_count(hsv, (40, 60, 50), (90, 255, 255))
    blue = color_pixel_count(hsv, (95, 70, 50), (135, 255, 255))

    counts = {
        "RED": red,
        "YELLOW": yellow,
        "GREEN": green,
        "BLUE": blue
    }

    detected_color = max(counts, key=counts.get)
    best_count = counts[detected_color]

    # Avoid declaring a color when no card is visible.
    if best_count < 1000:
        detected_color = "NO CARD / MOVE CARD INTO BOX"

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(
        frame,
        f"Detected: {detected_color}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    cv2.imshow("Uno Color Detection - Q quits", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()