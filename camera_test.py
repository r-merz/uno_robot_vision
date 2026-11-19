import cv2
from pathlib import Path

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open built-in camera.")
    raise SystemExit

Path("card_images").mkdir(exist_ok=True)
image_number = 0

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read a frame.")
        break

    cv2.imshow("Uno Camera Test - S saves, Q quits", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        filename = f"card_images/card_{image_number}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")
        image_number += 1

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()