## discard zone left hand scan zone right 
## discard zone has one top card only while hand scan zone has one robot card only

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

# Effective color currently in play.
# Normally matches the discard-card color; after a Wild it is the declared color.
active_color = None

# Single robot-ready state. It is updated every camera frame later.
vision_state = {
    "inspection_ready": False,
    "discard": None,
    "hand_scan": None,
    "hand_card_captured": False,
    "robot_hand": [None] * 10,
    "legal_slot": None
}

def set_top_discard_card(color, rank, declared_color=None):
    global top_discard_card
    global active_color

    top_discard_card = {
        "color": color,
        "rank": rank
    }

    if color == "WILD":
        active_color = declared_color

        if active_color is None:
            print("\nTop discard: WILD -- waiting for declared color.\n")
        else:
            print(f"\nTop discard: WILD | active color: {active_color}\n")

    else:
        active_color = color
        print(f"\nTop discard: {color} {rank}\n")

def choose_wild_color():
    # Robot chooses the color it has most often after playing a Wild.
    colors = ["RED", "YELLOW", "GREEN", "BLUE"]

    color_counts = {
        color: sum(
            card is not None and card["color"] == color
            for card in robot_hand
        )
        for color in colors
    }

    return max(colors, key=color_counts.get)


def declare_wild_color(color):
    global active_color

    if top_discard_card is None:
        print("Cannot declare a color: no discard card is stored.")
        return

    if top_discard_card["color"] != "WILD":
        print("Cannot declare a color: top discard is not a WILD.")
        return

    active_color = color
    print(f"Wild declared color: {active_color}")
    report_legal_move()

def find_legal_card_slot():
    if top_discard_card is None or active_color is None:
        return None

    wild_slot = None

    for slot, card in enumerate(robot_hand):
        if card is None:
            continue

        if card["color"] == "WILD":
            if wild_slot is None:
                wild_slot = slot
            continue

        same_color = card["color"] == active_color

        same_rank = (
            top_discard_card["rank"] is not None
            and card["rank"] == top_discard_card["rank"]
        )

        if same_color or same_rank:
            return slot

    return wild_slot

def play_card_from_slot(slot):
    card = robot_hand[slot]

    if card is None:
        print(f"Cannot play slot {slot}: it is empty.")
        return

    if card["color"] == "WILD":
        chosen_color = choose_wild_color()

        set_top_discard_card(
            "WILD",
            None,
            declared_color=chosen_color
        )

        remove_card_from_hand(slot)

        print(
            f"Robot played WILD from slot {slot}. "
            f"Declared color: {chosen_color}"
        )

    else:
        set_top_discard_card(card["color"], card["rank"])
        remove_card_from_hand(slot)

        print(
            f"Robot played {card['color']} {card['rank']} "
            f"from slot {slot}."
        )

CAMERA_INDEX = 0
MIN_MATCH_SCORE = 0.22

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION) # replace CAP_AVFOUNDATION (MAC only) with CAP_DSHOW for Windows 

# Request a faster, lower-resolution live stream.
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Request only the newest available frame instead of a queue of old frames.
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    print("Could not open camera.")
    raise SystemExit

print(
    "Camera resolution:",
    int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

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

# automatic scan settings 
# Automatic two-zone scan settings.
AUTO_CONFIRM_FRAMES = 3
DISCARD_MIN_CONFIDENCE = 50
HAND_MIN_CONFIDENCE = 50 
HAND_EMPTY_FRAMES_TO_REARM = 4 # after hand card is saved, remain locked until hand zone reports no card for 5 consecutive frames

hand_scan_history = deque(maxlen=AUTO_CONFIRM_FRAMES)
discard_history = deque(maxlen=AUTO_CONFIRM_FRAMES)

hand_scan_locked = False
hand_empty_frames = 0
last_discard_identity = None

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

    # if black > 0.25 * total_pixels:
    #     return "WILD"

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

def find_card_contour(zone_image):
    gray = cv2.cvtColor(zone_image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(corners) == 4 and cv2.contourArea(corners) > 1500:
            return corners

    return None


def scan_card_in_zone(zone_image):
    card_contour = find_card_contour(zone_image)

    if card_contour is None:
        return None

    flat_card = warp_card(zone_image, card_contour)
    detected_color, _, _ = detect_card_type(flat_card)

    # Wild cards do not need number-template matching.
    if detected_color == "WILD":
        return {
            "color": "WILD",
            "rank": None,
            "confidence": 100,
            "flat_card": flat_card,
            "contour": card_contour
        }

    # Use the same three number regions as the existing single-card detector.
    center_crop = flat_card[120:340, 60:240].copy()
    top_left_crop = flat_card[15:135, 10:115].copy()
    bottom_right_crop = flat_card[315:435, 185:290].copy()

    bottom_right_crop = cv2.rotate(
        bottom_right_crop,
        cv2.ROTATE_180
    )

    center_digit, center_score, center_angle = best_digit_match(
        center_crop,
        template_sets["CENTER"],
        FULL_ANGLE_SEARCH
    )

    corner_angles = [
        (center_angle + offset) % 360
        for offset in CORNER_ANGLE_OFFSETS
    ]

    top_digit, top_score, _ = best_digit_match(
        top_left_crop,
        template_sets["TOP_LEFT"],
        corner_angles
    )

    bottom_digit, bottom_score, _ = best_digit_match(
        bottom_right_crop,
        template_sets["BOTTOM_RIGHT"],
        corner_angles
    )

    results = [
        (center_digit, center_score),
        (top_digit, top_score),
        (bottom_digit, bottom_score)
    ]

    valid_digits = [
        digit for digit, score in results
        if score >= MIN_MATCH_SCORE
    ]

    if not valid_digits:
        detected_number = "UNKNOWN"
    else:
        detected_number = max(
            set(valid_digits),
            key=valid_digits.count
        )

        agreement_count = valid_digits.count(detected_number)

        # Require two agreeing areas, unless the center result is very strong.
        if agreement_count < 2 and center_score < 0.45:
            detected_number = "UNKNOWN"

    confidence = int(
        100 * max(center_score, top_score, bottom_score)
    )

    return {
        "color": detected_color,
        "rank": detected_number,
        "confidence": confidence,
        "flat_card": flat_card,
        "contour": card_contour
    }


def format_card_result(card_result):
    if card_result is None:
        return "NO CARD"

    if card_result["color"] == "WILD":
        return "WILD"

    return (
        f"{card_result['color']} {card_result['rank']} "
        f"({card_result['confidence']}%)"
    )


def card_result_is_usable(card_result):
    if card_result is None:
        return False

    if card_result["color"] == "WILD":
        return True

    return card_result["rank"] != "UNKNOWN"

def next_empty_hand_slot():
    for slot, card in enumerate(robot_hand):
        if card is None:
            return slot

    return None


def confirmed_card_identity(card_result, history):
    # Do not save NO CARD or UNKNOWN results.
    if not card_result_is_usable(card_result):
        history.clear()
        return None

    identity = (
        card_result["color"],
        card_result["rank"]
    )

    history.append(identity)

    if len(history) < AUTO_CONFIRM_FRAMES:
        return None

    if all(item == identity for item in history):
        return identity

    return None

def discard_ready_identity(card_result):
    if not card_result_is_usable(card_result):
        return None

    if card_result["confidence"] < DISCARD_MIN_CONFIDENCE:
        return None

    return (
        card_result["color"],
        card_result["rank"]
    )

def hand_ready_identity(card_result):
    if not card_result_is_usable(card_result):
        return None

    if card_result["confidence"] < HAND_MIN_CONFIDENCE:
        return None

    return (
        card_result["color"],
        card_result["rank"]
    )

# automate legal card thinking without moving any card
def report_legal_move():
    # Only reports a recommendation. It does not move or remove any card.
    if top_discard_card is None:
        return

    legal_slot = find_legal_card_slot()

    if legal_slot is None:
        print("Decision: no legal card; robot should draw.")

    else:
        card = robot_hand[legal_slot]

        if card["color"] == "WILD":
            print(f"Decision: robot may play slot {legal_slot}: WILD")
        else:
            print(
                f"Decision: robot may play slot {legal_slot}: "
                f"{card['color']} {card['rank']}"
            )


def auto_update_game_state(discard_result, hand_result):
    global hand_scan_locked
    global hand_empty_frames
    global last_discard_identity

    # --- HAND SCAN ZONE ---
    # Rearm only after the prior card has left the hand-scan zone.
    if hand_result is None:
        hand_empty_frames += 1

        if hand_empty_frames >= HAND_EMPTY_FRAMES_TO_REARM:
            hand_scan_locked = False
            hand_scan_history.clear()

    else:
        hand_empty_frames = 0

        # hand_identity = confirmed_card_identity(
        #     hand_result,
        #     hand_scan_history
        # )

        # Save the hand card immediately once its score reaches 50%.
        hand_identity = hand_ready_identity(hand_result)

        if hand_identity is not None and not hand_scan_locked:
            empty_slot = next_empty_hand_slot()

            if empty_slot is None:
                print("Robot hand is full: no empty slot available.")
                hand_scan_locked = True
                # Re-evaluate the robot's best legal card after inventory changes.
                report_legal_move()

            else:
                add_card_to_hand(
                    empty_slot,
                    hand_result["color"],
                    hand_result["rank"]
                )

                print(
                    f"Auto-saved HAND card to slot {empty_slot}: "
                    f"{format_card_result(hand_result)}"
                )

                # Prevent repeated saving until this card leaves the zone.
                hand_scan_locked = True

    # --- DISCARD ZONE ---
    # Update only when a newly recognized top card differs from the last one.
    # Discard saves immediately when its score is at least 50%.
    # currently blocks duplicates 
    # Use the same multi-frame confirmation process as the hand-scan zone.
    # discard_identity = confirmed_card_identity(
    #     discard_result,
    #     discard_history
    # )

    # Save a recognized discard card as soon as its score reaches 25%.
    discard_identity = discard_ready_identity(discard_result)

    if (
        discard_identity is not None
        and discard_identity != last_discard_identity
    ):
        set_top_discard_card(
            discard_result["color"],
            discard_result["rank"]
        )

        print(
            "Auto-saved DISCARD card:",
            format_card_result(discard_result)
        )

        last_discard_identity = discard_identity # discard auto-save
        report_legal_move() # auto print legal recommendation whenever top discard changes 

def update_vision_state(discard_result, hand_result):
    global vision_state

    # Use confirmed game-state discard data, not a temporary raw reading.
    if top_discard_card is None:
        confirmed_discard = None
    else:
        confirmed_discard = {
            "color": top_discard_card["color"],
            "rank": top_discard_card["rank"]
        }

    # Hand scan is included only when the camera has a usable result.
    if card_result_is_usable(hand_result):
        confirmed_hand_scan = {
            "color": hand_result["color"],
            "rank": hand_result["rank"],
            "confidence": hand_result["confidence"]
        }
    else:
        confirmed_hand_scan = None

    # Make a copy so robot code cannot accidentally alter inventory.
    hand_copy = [
        card.copy() if card is not None else None
        for card in robot_hand
    ]

    if top_discard_card is None:
        legal_slot = None
    else:
        legal_slot = find_legal_card_slot()

    discard_ready = confirmed_discard is not None
    hand_ready = confirmed_hand_scan is not None

    vision_state = {
        "inspection_ready": discard_ready and hand_ready,
        "discard": confirmed_discard,
        "hand_scan": confirmed_hand_scan,
        "hand_card_captured": hand_scan_locked,
        "robot_hand": hand_copy,
        "legal_slot": legal_slot, 
        "active_color": active_color, 
    }


while True:
    success, frame = camera.read()

    if not success:
        break

    # rotate camera image 180 degrees (upside down to right side up)
    frame = cv2.flip(frame, -1) #0 for vertical flip only, 1 for horizontal mirror only

    # Keep an untouched image for contour detection.
    clean_frame = frame.copy()
    frame_height, frame_width = frame.shape[:2]

    # Portrait card-sized zones with a small margin around each card.
    discard_zone = (
        int(frame_width * 0.25),
        int(frame_height * 0.20),
        int(frame_width * 0.47),
        int(frame_height * 0.80)
    )

    hand_zone = (
        int(frame_width * 0.53),
        int(frame_height * 0.20),
        int(frame_width * 0.75),
        int(frame_height * 0.80)
    )

    # Crop each zone from the clean frame, then identify its card separately.
    discard_image = clean_frame[
        discard_zone[1]:discard_zone[3],
        discard_zone[0]:discard_zone[2]
    ]

    hand_image = clean_frame[
        hand_zone[1]:hand_zone[3],
        hand_zone[0]:hand_zone[2]
    ]

    discard_result = scan_card_in_zone(discard_image)
    hand_result = scan_card_in_zone(hand_image)

    # automatic updater
    auto_update_game_state(discard_result, hand_result)

    # update dictionary every frame 
    update_vision_state(discard_result, hand_result)

    # Draw fixed zone outlines.
    cv2.rectangle(
        frame,
        (discard_zone[0], discard_zone[1]),
        (discard_zone[2], discard_zone[3]),
        (255, 0, 0),
        3
    )

    cv2.rectangle(
        frame,
        (hand_zone[0], hand_zone[1]),
        (hand_zone[2], hand_zone[3]),
        (0, 165, 255),
        3
    )

    # Live results for both cards.
    discard_text = f"DISCARD: {format_card_result(discard_result)}"
    hand_text = f"HAND: {format_card_result(hand_result)}"

    cv2.putText(
        frame,
        discard_text,
        (discard_zone[0] + 10, discard_zone[1] + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        hand_text,
        (hand_zone[0] + 10, hand_zone[1] + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 165, 255),
        2
    )

    # Show the perspective-corrected version of each found card.
    if discard_result is not None:
        cv2.imshow(
            "Discard Card - Straightened",
            discard_result["flat_card"]
        )

    if hand_result is not None:
        cv2.imshow(
            "Hand Card - Straightened",
            hand_result["flat_card"]
        )

    cv2.putText(
        frame,
        "AUTO SCAN | P: choose | V: Vision state dictionary | Q: quit",
        (20, frame_height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2
    )

    cv2.imshow("Uno Card Vision - Q quits", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    # T saves the card currently visible in the discard zone.
    if key == ord("t"):
        if not card_result_is_usable(discard_result):
            print("Discard was not saved: wait for a recognized discard card.")
        else:
            set_top_discard_card(
                discard_result["color"],
                discard_result["rank"]
            )

    # P displays the first legal inventory card.
    if key == ord("p"):
        legal_slot = find_legal_card_slot()

        if top_discard_card is None:
            print("Cannot choose: scan the discard card and press T first.")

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

    # Human declares the active color after playing a Wild.
    wild_color_keys = {
        ord("r"): "RED",
        ord("y"): "YELLOW",
        ord("g"): "GREEN",
        ord("b"): "BLUE"
    }

    if key in wild_color_keys:
        declare_wild_color(wild_color_keys[key])

    # V prints the one robot-ready state object.
    if key == ord("v"):
        print("\n--- VISION STATE ---")
        print(vision_state)
        print("--------------------\n")


    # 0 through 9 saves the card currently visible in the hand-scan zone.
    if ord("0") <= key <= ord("9"):
        slot = key - ord("0")

        if not card_result_is_usable(hand_result):
            print("Card was not saved: wait for a recognized hand card.")

        else:
            add_card_to_hand(
                slot,
                hand_result["color"],
                hand_result["rank"]
            )
            print(f"Saved hand-scan card to slot {slot}.")

# cleanup 
camera.release()
cv2.destroyAllWindows()