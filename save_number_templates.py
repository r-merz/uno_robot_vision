import cv2
import numpy as np
from pathlib import Path

CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    raise SystemExit

Path("number_templates").mkdir(exist_ok=True)

def order_points(points):
    points = points.reshape(4, 2).astype("float32")

    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0] = points[np.argmin(points.sum(axis=1))]
    ordered[2] = points[np.argmax(points.sum(axis=1))]
    ordered[1] = points[np.argmin(np.diff(points, axis=1))]
    ordered[3] = points[np.argmax(np.diff(points, axis=1))]

    return ordered

def warp_card(frame, contour):
    source = order_points(contour)

    top_edge = np.linalg.norm(source[1] - source[0])
    left_edge = np.linalg.norm(source[3] - source[0])

    if top_edge > left_edge:
        width, height = 450, 300
    else:
        width, height = 300, 450

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(source, destination)
    warped = cv2.warpPerspective(frame, matrix, (width, height))

    # Return every card as a portrait image.
    if width > height:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    return warped

while True:
    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    card_contour = None

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(corners) == 4 and cv2.contourArea(corners) > 1500:
            card_contour = corners
            break

    if card_contour is not None:
        cv2.drawContours(frame, [card_contour], -1, (0, 255, 0), 3)

        flat_card = warp_card(frame, card_contour)

        # Clean copies: green preview boxes cannot get saved into templates.
        center_crop = flat_card[120:340, 60:240].copy()
        top_left_crop = flat_card[15:135, 10:115].copy()
        bottom_right_crop = flat_card[315:435, 185:290].copy()

        # Turn bottom-right number upright before saving.
        bottom_right_crop = cv2.rotate(
            bottom_right_crop,
            cv2.ROTATE_180
        )

        # Draw preview guides only on a separate copy.
        preview = flat_card.copy()
        cv2.rectangle(preview, (60, 120), (240, 340), (0, 255, 0), 2)
        cv2.rectangle(preview, (10, 15), (115, 135), (255, 0, 0), 2)
        cv2.rectangle(preview, (185, 315), (290, 435), (0, 0, 255), 2)

        cv2.putText(
            frame,
            "Press 0-9 to save all 3 templates",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Straightened Card", preview)
        cv2.imshow("Center Number", center_crop)
        cv2.imshow("Top Left Number", top_left_crop)
        cv2.imshow("Bottom Right Number", bottom_right_crop)

    else:
        center_crop = None
        top_left_crop = None
        bottom_right_crop = None

        cv2.putText(
            frame,
            "NO CARD FOUND",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    cv2.imshow("Template Capture - Q quits", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if center_crop is not None and ord("0") <= key <= ord("9"):
        digit = chr(key)

        existing_samples = list(
            Path("number_templates").glob(f"center_{digit}_*.png")
        )

        sample_number = len(existing_samples) + 1

        cv2.imwrite(
            f"number_templates/center_{digit}_{sample_number:02d}.png",
            center_crop
        )

        cv2.imwrite(
            f"number_templates/top_left_{digit}_{sample_number:02d}.png",
            top_left_crop
        )

        cv2.imwrite(
            f"number_templates/bottom_right_{digit}_{sample_number:02d}.png",
            bottom_right_crop
        )

        print(
            f"Saved sample {sample_number} for digit {digit} "
            f"(center, top-left, bottom-right)"
        )

camera.release()
cv2.destroyAllWindows()