import cv2
import numpy as np

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open built-in camera.")
    raise SystemExit

def order_points(points):
    points = points.reshape(4, 2).astype("float32")

    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0] = points[np.argmin(points.sum(axis=1))]  # top-left
    ordered[2] = points[np.argmax(points.sum(axis=1))]  # bottom-right
    ordered[1] = points[np.argmin(np.diff(points, axis=1))]  # top-right
    ordered[3] = points[np.argmax(np.diff(points, axis=1))]  # bottom-left

    return ordered

def warp_card(frame, contour):
    source = order_points(contour)

    card_width = 300
    card_height = 450

    destination = np.array([
        [0, 0],
        [card_width - 1, 0],
        [card_width - 1, card_height - 1],
        [0, card_height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(frame, matrix, (card_width, card_height))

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

        if len(corners) == 4 and cv2.contourArea(corners) > 5000:
            card_contour = corners
            break

    if card_contour is not None:
        cv2.drawContours(frame, [card_contour], -1, (0, 255, 0), 3)

        flat_card = warp_card(frame, card_contour)
        cv2.imshow("Straightened Uno Card", flat_card)

        cv2.putText(
            frame, "CARD FOUND",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 3
        )
    else:
        cv2.putText(
            frame, "NO CARD FOUND",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 0, 255), 3
        )

    cv2.imshow("Camera - Q quits", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()