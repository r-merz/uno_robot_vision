import cv2
import numpy as np
from pathlib import Path

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open built-in camera.")
    raise SystemExit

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

    width = 300
    height = 450

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(frame, matrix, (width, height))

def prepare_number_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    gray = cv2.resize(gray, (100, 125))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(gray, 50, 150)

# Load saved number templates.
templates = {}

for digit in range(10):
    filename = Path(f"number_templates/number_{digit}.png")
    image = cv2.imread(str(filename))

    if image is None:
        print(f"Missing template: {filename}")
        raise SystemExit

    templates[digit] = prepare_number_image(image)

while True:
    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    card_contour = None

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(corners) == 4 and cv2.contourArea(corners) > 1500: #1500 controls how far of a distance camera can pick up cards
            card_contour = corners
            break

    if card_contour is not None:
        cv2.drawContours(frame, [card_contour], -1, (0, 255, 0), 3)

        flat_card = warp_card(frame, card_contour)

        # Must match the exact crop used when saving templates.
        number_crop = flat_card[10:135, 10:110]
        number_edges = prepare_number_image(number_crop)

        scores = {}

        for digit, template in templates.items():
            result = cv2.matchTemplate(
                number_edges,
                template,
                cv2.TM_CCOEFF_NORMED
            )
            scores[digit] = result[0][0]

        detected_number = max(scores, key=scores.get)
        confidence = scores[detected_number]

        cv2.rectangle(flat_card, (10, 10), (110, 135), (0, 255, 0), 2)

        cv2.putText(
            flat_card,
            f"Number: {detected_number}  Score: {confidence:.2f}",
            (10, 425),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        cv2.imshow("Straightened Card", flat_card)
        cv2.imshow("Number Edges", number_edges)

        cv2.putText(
            frame,
            f"Detected Number: {detected_number}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

    else:
        cv2.putText(
            frame,
            "NO CARD FOUND",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    cv2.imshow("Uno Number Detection - Q quits", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()