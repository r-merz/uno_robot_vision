import cv2
import numpy as np
from pathlib import Path
from collections import deque 

# Robot hand inventory: physical slots 0 through 6, left to right.
robot_hand = [None] * 10

def add_card_to_hand(slot, color, rank):
    robot_hand[slot] = {
        "color": color,
        "rank": rank
    }
    print_hand()

def remove_card_from_hand(slot):
    robot_hand[slot] = None
    print_hand()

def print_hand():
    print("\n--- ROBOT HAND INVENTORY ---")

    for slot, card in enumerate(robot_hand):
        if card is None:
            print(f"Slot {slot}: empty")
        elif card["color"] == "WILD":
            print(f"Slot {slot}: WILD")
        else:
            print(f"Slot {slot}: {card['color']} {card['rank']}")

    print("----------------------------\n")

# Current card on top of the discard pile.
top_discard_card = None

def set_top_discard_card(color, rank):
    global top_discard_card

    top_discard_card = {
        "color": color,
        "rank": rank
    }

    if color == "WILD":
        print("\nTop discard: WILD\n")
    else:
        print(f"\nTop discard: {color} {rank}\n")

def find_legal_card_slot():
    # Cannot choose a card until the discard pile has been scanned.
    if top_discard_card is None:
        return None

    wild_slot = None

    for slot, card in enumerate(robot_hand):
        if card is None:
            continue

        # Keep a Wild as a fallback if no normal card is legal.
        if card["color"] == "WILD":
            if wild_slot is None:
                wild_slot = slot
            continue

        same_color = card["color"] == top_discard_card["color"]
        same_rank = card["rank"] == top_discard_card["rank"]

        if same_color or same_rank:
            return slot

    return wild_slot

def play_card_from_slot(slot):
    card = robot_hand[slot]

    if card is None:
        print(f"Cannot play slot {slot}: it is empty.")
        return

    # The played card becomes the new top discard card.
    set_top_discard_card(card["color"], card["rank"])

    # The physical hand slot is now empty.
    remove_card_from_hand(slot)

    if card["color"] == "WILD":
        print(f"Robot played WILD from slot {slot}.")
    else:
        print(
            f"Robot played {card['color']} {card['rank']} "
            f"from slot {slot}."
        )

CAMERA_INDEX = 0
MIN_MATCH_SCORE = 0.22

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    raise SystemExit


# stability settings 
STABLE_FRAMES_REQUIRED = 5
MAX_CENTER_SHIFT = 12       # pixels of allowed movement between frames
MAX_AREA_CHANGE = 0.08      # 8% allowed card-area change

previous_center = None
previous_area = None
stable_frames = 0

FULL_ANGLE_SEARCH = list(range(0, 360, 10))
CORNER_ANGLE_OFFSETS = [-10, 0, 10]

PREDICTION_WINDOW = 5
prediction_history = deque(maxlen=PREDICTION_WINDOW)

# Card currently confirmed by the camera.
# It is None until vision has a usable result.
last_confirmed_card = None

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

    # Return a portrait-format card, regardless of physical orientation.
    if width > height:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    return warped


def prepare_digit(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (160, 160))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(gray, 50, 150)


# compare 36 different rotations 
# def rotations(image):
#     height, width = image.shape[:2]
#     center = (width // 2, height // 2)

#     variants = {}

#     # Test every 10 degrees, including the four major orientations.
#     for angle in range(0, 360, 10):
#         matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

#         variants[angle] = cv2.warpAffine(
#             image,
#             matrix,
#             (width, height),
#             flags=cv2.INTER_LINEAR,
#             borderMode=cv2.BORDER_REPLICATE
#         )

#     return variants


# def best_digit_match(crop, region_templates):
#     processed = prepare_digit(crop)

#     best_digit = None
#     best_score = -1
#     best_angle = 0

#     for angle, rotated_crop in rotations(processed).items():
#         for digit, template in region_templates.items():
#             result = cv2.matchTemplate(
#                 rotated_crop,
#                 template,
#                 cv2.TM_CCOEFF_NORMED
#             )

#             score = result[0][0]

#             if score > best_score:
#                 best_digit = digit
#                 best_score = score
#                 best_angle = angle

#     return best_digit, best_score, best_angle

def rotate_image(image, angle):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )


def best_digit_match(crop, region_templates, angle_list):
    processed = prepare_digit(crop)

    best_digit = None
    best_score = -1
    best_angle = 0

    for angle in angle_list:
        rotated_crop = rotate_image(processed, angle)

        for digit, template_list in region_templates.items():
            for template in template_list:
                result = cv2.matchTemplate(
                    rotated_crop,
                    template,
                    cv2.TM_CCOEFF_NORMED
                )

                score = result[0][0]

                if score > best_score:
                    best_digit = digit
                    best_score = score
                    best_angle = angle

    return best_digit, best_score, best_angle


def detect_card_type(flat_card):
    # Inner region only: avoids the white card border.
    color_roi = flat_card[65:385, 20:280]
    hsv = cv2.cvtColor(color_roi, cv2.COLOR_BGR2HSV)

# Wild cards are primarily black in the central card region.
    black = cv2.countNonZero(
        cv2.inRange(hsv, (0, 0, 0), (179, 255, 70))
    )

    total_pixels = color_roi.shape[0] * color_roi.shape[1]

    if black > 0.25 * total_pixels:
        return "WILD"

    red_mask = (
        cv2.inRange(hsv, (0, 80, 60), (10, 255, 255)) +
        cv2.inRange(hsv, (170, 80, 60), (179, 255, 255))
    )

    yellow_mask = cv2.inRange(hsv, (18, 80, 80), (38, 255, 255))
    green_mask = cv2.inRange(hsv, (40, 60, 50), (90, 255, 255))
    blue_mask = cv2.inRange(hsv, (95, 70, 50), (135, 255, 255))
    black_mask = cv2.inRange(hsv, (0, 0, 0), (179, 255, 85))

    color_counts = {
        "RED": cv2.countNonZero(red_mask),
        "YELLOW": cv2.countNonZero(yellow_mask),
        "GREEN": cv2.countNonZero(green_mask),
        "BLUE": cv2.countNonZero(blue_mask)
    }

    black_count = cv2.countNonZero(black_mask)
    total_pixels = color_roi.shape[0] * color_roi.shape[1]
    black_ratio = black_count / total_pixels

    # Wild card: black background plus all four colors in its symbol.
    all_four_strong = all(
        count > 5000
        for count in color_counts.values()
    )

    multicolor_ratio = (
        sum(color_counts.values()) / total_pixels
    )

    if all_four_strong and multicolor_ratio > 0.50:
        return "WILD", color_counts, black_ratio
    normal_color = max(color_counts, key=color_counts.get)

    return normal_color, color_counts, black_ratio

# Load all saved template samples for center, top-left, and bottom-right.
template_sets = {
    "CENTER": {},
    "TOP_LEFT": {},
    "BOTTOM_RIGHT": {}
}

template_prefixes = {
    "CENTER": "center",
    "TOP_LEFT": "top_left",
    "BOTTOM_RIGHT": "bottom_right"
}

for digit in range(10):
    for region, prefix in template_prefixes.items():
        template_files = sorted(
            Path("number_templates").glob(
                f"{prefix}_{digit}_*.png"
            )
        )

        if not template_files:
            print(
                f"No {region} templates found for digit {digit}"
            )
            raise SystemExit

        template_sets[region][digit] = []

        for filename in template_files:
            image = cv2.imread(str(filename))

            if image is None:
                print(f"Could not read template: {filename}")
                raise SystemExit

            template_sets[region][digit].append(
                prepare_digit(image)
            )

# # Temporary inventory test
# add_card_to_hand(0, "RED", 7)
# add_card_to_hand(1, "BLUE", 3)
# add_card_to_hand(2, "WILD", None)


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

    ## stability check 
    if card_contour is not None:
        current_center = np.mean(
            card_contour.reshape(4, 2),
            axis=0
        )
        current_area = cv2.contourArea(card_contour)

        if previous_center is not None:
            center_shift = np.linalg.norm(
                current_center - previous_center
            )

            area_change = abs(
                current_area - previous_area
            ) / max(previous_area, 1)

            if (
                center_shift < MAX_CENTER_SHIFT
                and area_change < MAX_AREA_CHANGE
            ):
                stable_frames += 1
            else:
                stable_frames = 0
        else:
            stable_frames = 0

        previous_center = current_center
        previous_area = current_area

        # Do not identify a card until it has stopped moving.
        if stable_frames < STABLE_FRAMES_REQUIRED:
            prediction_history.clear()
            cv2.drawContours(
                frame,
                [card_contour],
                -1,
                (0, 255, 255),
                3
            )

            cv2.putText(
                frame,
                f"Hold card still: {stable_frames}/{STABLE_FRAMES_REQUIRED}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow("Uno Card Vision - Q quits", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            continue

    else:
        previous_center = None
        previous_area = None
        stable_frames = 0
    if card_contour is not None:
        cv2.drawContours(frame, [card_contour], -1, (0, 255, 0), 3)

        flat_card = warp_card(frame, card_contour)
        detected_color, color_counts, black_ratio = detect_card_type(flat_card)
        wild_debug = (
            f"R:{color_counts['RED']} "
            f"Y:{color_counts['YELLOW']} "
            f"G:{color_counts['GREEN']} "
            f"B:{color_counts['BLUE']} "
            f"Black:{black_ratio:.2f}"
        )

        cv2.putText(
            frame,
            wild_debug,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )

        if detected_color == "WILD":
            detected_number = ""
            result_text = "Detected: WILD"

        else:
            # Same three regions used when templates were captured.
            center_crop = flat_card[120:340, 60:240].copy()
            top_left_crop = flat_card[15:135, 10:115].copy()
            bottom_right_crop = flat_card[315:435, 185:290].copy()

            # Bottom-right is printed upside down relative to top-left.
            bottom_right_crop = cv2.rotate(
                bottom_right_crop,
                cv2.ROTATE_180
            )

            # center_digit, center_score, center_angle = best_digit_match(
            #     center_crop,
            #     template_sets["CENTER"]
            # )

            # top_digit, top_score, top_angle = best_digit_match(
            #     top_left_crop,
            #     template_sets["TOP_LEFT"]
            # )

            # bottom_digit, bottom_score, bottom_angle = best_digit_match(
            #     bottom_right_crop,
            #     template_sets["BOTTOM_RIGHT"]
            # )

            center_digit, center_score, center_angle = best_digit_match(
                center_crop,
                template_sets["CENTER"],
                FULL_ANGLE_SEARCH
            )

            corner_angles = [
                (center_angle + offset) % 360
                for offset in CORNER_ANGLE_OFFSETS
            ]

            top_digit, top_score, top_angle = best_digit_match(
                top_left_crop,
                template_sets["TOP_LEFT"],
                corner_angles
            )

            bottom_digit, bottom_score, bottom_angle = best_digit_match(
                bottom_right_crop,
                template_sets["BOTTOM_RIGHT"],
                corner_angles
            )

            results = [
                ("CENTER", center_digit, center_score, center_angle),
                ("TOP", top_digit, top_score, top_angle),
                ("BOTTOM", bottom_digit, bottom_score, bottom_angle)
            ]

            # Vote only with results that meet the minimum confidence.
            valid_digits = [
                digit for _, digit, score, _ in results
                if score >= MIN_MATCH_SCORE
            ]

            if valid_digits:
                detected_number = max(
                    set(valid_digits),
                    key=valid_digits.count
                )
            else:
                detected_number = "UNKNOWN"

            # Require two agreeing regions. Center alone can pass only
            # with a much stronger score.
            agreement_count = valid_digits.count(detected_number)

            # wait for three consistent frames before accepting a num 
            # show confidence based on how consistently that num appears
            # in recent five-frame window 
            if agreement_count < 2 and center_score < 0.45:
                detected_number = "UNKNOWN"

            if detected_number != "UNKNOWN":
                prediction_history.append(detected_number)

            if len(prediction_history) < 3:
                detected_number = "CHECKING"
                confidence = 0

            else:
                voted_number = max(
                    set(prediction_history),
                    key=prediction_history.count
                )

                vote_count = prediction_history.count(voted_number)
                confidence = int(
                    100 * vote_count / len(prediction_history)
                )

                if vote_count >= 3:
                    detected_number = voted_number
                else:
                    detected_number = "UNKNOWN"

            result_text = (
                f"Detected: {detected_color} {detected_number} "
                f"| confidence: {confidence}%"
            )

            cv2.putText(
                flat_card,
                f"C:{center_digit} {center_score:.2f}",
                (10, 370),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

            cv2.putText(
                flat_card,
                f"TL:{top_digit} {top_score:.2f}",
                (10, 395),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 0),
                1
            )

            cv2.putText(
                flat_card,
                f"BR:{bottom_digit} {bottom_score:.2f}",
                (10, 420),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1
            )

            cv2.imshow("Center Number", center_crop)
            cv2.imshow("Top Left Number", top_left_crop)
            cv2.imshow("Bottom Right Number", bottom_right_crop)

            # Make the most recent reliable card available to the inventory.
        if detected_color == "WILD":
            last_confirmed_card = {
                "color": "WILD",
                "rank": None
            }

        elif detected_number not in ("UNKNOWN", "CHECKING"):
            last_confirmed_card = {
                "color": detected_color,
                "rank": detected_number
            }

        else:
            last_confirmed_card = None
        cv2.putText(
            frame,
            result_text,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            3
        )

        cv2.imshow("Straightened Uno Card", flat_card)

    else:
        last_confirmed_card = None 
        cv2.putText(
            frame,
            "NO CARD FOUND",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    cv2.imshow("Uno Card Vision - Q quits", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    # Press T to save the confirmed card as the top discard card.
    if key == ord("t"):
        if last_confirmed_card is None:
            print("Top discard was not saved: wait for a confirmed result first.")
        else:
            set_top_discard_card(
                last_confirmed_card["color"],
                last_confirmed_card["rank"]
            )

    # Press P to show the first legal card the robot can play.
    if key == ord("p"):
       legal_slot = find_legal_card_slot()

       if top_discard_card is None:
           print("Cannot choose a card: scan the top discard card and press T first.")

       elif legal_slot is None:
           print("No legal card available: robot must draw a card.")

       else:
           card = robot_hand[legal_slot]

           if card["color"] == "WILD":
               print(f"Robot should play slot {legal_slot}: WILD")
           else:
               print(
                   f"Robot should play slot {legal_slot}: "
                   f"{card['color']} {card['rank']}"
               )

    # Press R after moving the suggested physical card to the discard pile.
    if key == ord("r"):
       legal_slot = find_legal_card_slot()

       if top_discard_card is None:
           print("Cannot play: scan the top discard card and press T first.")

       elif legal_slot is None:
           print("Cannot play: no legal card is available.")

       else:
           play_card_from_slot(legal_slot)

    # Press 0 through 6 to store the confirmed card in that hand slot.
    if ord("0") <= key <= ord("9"):
        slot = key - ord("0")

        if last_confirmed_card is None:
            print("Card was not saved: wait for a confirmed result first.")

        else:
            add_card_to_hand(
                slot,
                last_confirmed_card["color"],
                last_confirmed_card["rank"]
            )
            print(f"Saved detected card to slot {slot}.")

camera.release()
cv2.destroyAllWindows()