import colorsys
import math
import os
import random
import time
import urllib.request
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

if "__file__" in globals():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    SCRIPT_DIR = os.getcwd()

MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_model():
    """Unduh model MediaPipe jika belum tersedia."""
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model hand_landmarker.task (sekali saja)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Selesai.")


def px(lm, index, w, h):
    """Ubah koordinat landmark ke koordinat piksel."""
    point = lm[index]
    return np.array([point.x * w, point.y * h], dtype=np.float32)


def dist(a, b):
    return float(np.linalg.norm(a - b))


def angle_degrees(a, b, c):
    """Hitung sudut ABC dalam derajat."""
    ba = a - b
    bc = c - b
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))

    if denominator < 1e-6:
        return 0.0

    cosine = float(np.dot(ba, bc) / denominator)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def hand_size(lm, w, h):
    """Perkiraan ukuran tangan dari pergelangan ke pangkal jari tengah."""
    return dist(px(lm, 0, w, h), px(lm, 9, w, h))


def finger_extended(lm, mcp, pip, tip, w, h):
    """Periksa apakah jari lurus dan menjauhi pergelangan."""
    wrist = px(lm, 0, w, h)
    mcp_point = px(lm, mcp, w, h)
    pip_point = px(lm, pip, w, h)
    tip_point = px(lm, tip, w, h)

    straight = angle_degrees(mcp_point, pip_point, tip_point) >= 145.0
    extended = dist(tip_point, wrist) > dist(pip_point, wrist) * 1.03

    return straight and extended


def hand_state(lm, w, h):
    """Status jempol, telunjuk, jari tengah, manis, dan kelingking."""
    wrist = px(lm, 0, w, h)

    thumb_mcp = px(lm, 2, w, h)
    thumb_ip = px(lm, 3, w, h)
    thumb_tip = px(lm, 4, w, h)

    thumb_angle = angle_degrees(thumb_mcp, thumb_ip, thumb_tip)
    thumb_extended = (
        thumb_angle >= 135.0
        and dist(thumb_tip, wrist) > dist(thumb_ip, wrist) * 1.04
    )

    return {
        "thumb": thumb_extended,
        "index": finger_extended(lm, 5, 6, 8, w, h),
        "middle": finger_extended(lm, 9, 10, 12, w, h),
        "ring": finger_extended(lm, 13, 14, 16, w, h),
        "pinky": finger_extended(lm, 17, 18, 20, w, h),
    }


def palm_center(lm, w, h):
    """Perkiraan titik tengah telapak tangan."""
    points = [px(lm, i, w, h) for i in (0, 5, 9, 13, 17)]
    return np.mean(points, axis=0)


def is_thumbs_down(lm, w, h):
    state = hand_state(lm, w, h)
    other_fingers_folded = not (
        state["index"] or state["middle"] or state["ring"] or state["pinky"]
    )

    size = max(hand_size(lm, w, h), 1.0)
    center = palm_center(lm, w, h)
    thumb_tip_y = px(lm, 4, w, h)[1]

    thumb_points_down = thumb_tip_y > center[1] + size * 0.10

    return (
        state["thumb"]
        and other_fingers_folded
        and thumb_points_down
    )


def is_thumbs_up(lm, w, h):
    """Jempol lurus ke atas, sementara empat jari lainnya menekuk."""
    state = hand_state(lm, w, h)
    other_fingers_folded = not (
        state["index"] or state["middle"] or state["ring"] or state["pinky"]
    )

    size = max(hand_size(lm, w, h), 1.0)
    center = palm_center(lm, w, h)
    thumb_tip_y = px(lm, 4, w, h)[1]

    thumb_points_up = thumb_tip_y < center[1] - size * 0.10

    return (
        state["thumb"]
        and other_fingers_folded
        and thumb_points_up
    )


def is_open_palm(lm, w, h):
    """Telapak terbuka jika kelima jari terdeteksi lurus."""
    state = hand_state(lm, w, h)
    return all(state.values())


def is_rock(lm, w, h):
    state = hand_state(lm, w, h)
    return (
        state["index"]
        and state["pinky"]
        and not state["middle"]
        and not state["ring"]
    )


def is_pointing(lm, w, h):
    """Telunjuk lurus, sementara jari tengah, manis, dan kelingking menekuk."""
    state = hand_state(lm, w, h)
    return (
        state["index"]
        and not state["middle"]
        and not state["ring"]
        and not state["pinky"]
    )


def is_finger_heart(lm, w, h):
    """Ujung jempol dan telunjuk berdekatan, jari lainnya menekuk."""
    state = hand_state(lm, w, h)
    size = max(hand_size(lm, w, h), 1.0)

    tips_close = (
        dist(px(lm, 4, w, h), px(lm, 8, w, h))
        < size * 0.35
    )
    other_fingers_folded = not (
        state["middle"] or state["ring"] or state["pinky"]
    )

    return tips_close and other_fingers_folded


def is_two_hand_heart(hands, w, h):
    """Dua tangan membentuk hati dengan mempertemukan jempol dan telunjuk."""
    if len(hands) < 2:
        return False

    first, second = hands[0], hands[1]
    size = (
        hand_size(first, w, h) + hand_size(second, w, h)
    ) / 2.0
    size = max(size, 1.0)

    thumb_distance = dist(
        px(first, 4, w, h),
        px(second, 4, w, h),
    )
    index_distance = dist(
        px(first, 8, w, h),
        px(second, 8, w, h),
    )

    index_y = (
        px(first, 8, w, h)[1] + px(second, 8, w, h)[1]
    ) / 2.0
    thumb_y = (
        px(first, 4, w, h)[1] + px(second, 4, w, h)[1]
    ) / 2.0

    index_above_thumb = index_y < thumb_y - size * 0.08

    return (
        thumb_distance < size * 0.90
        and index_distance < size * 0.90
        and index_above_thumb
    )


def detect_gesture(hands, w, h):
    if not hands:
        return None

    if is_two_hand_heart(hands, w, h):
        return "love"

    for lm in hands:
        if is_rock(lm, w, h):
            return "disco"

    for lm in hands:
        if is_thumbs_down(lm, w, h):
            return "rain"

    for lm in hands:
        if is_finger_heart(lm, w, h):
            return "love"

    for lm in hands:
        if is_thumbs_up(lm, w, h):
            return "thumbs_up"

    for lm in hands:
        if is_open_palm(lm, w, h):
            return "open_palm"

    for lm in hands:
        if is_pointing(lm, w, h):
            return "laser"

    return None


# Partikel efek
rain_drops = []
hearts = []
snowflakes = []
confetti = []


def clear_effect_particles():
    rain_drops.clear()
    hearts.clear()
    snowflakes.clear()
    confetti.clear()


def effect_rain(frame):
    h, w = frame.shape[:2]

    # Gelapkan gambar dan beri tint biru.
    tint = np.full_like(frame, (80, 40, 20))
    frame = cv2.addWeighted(frame, 0.7, tint, 0.3, 0)

    for _ in range(15):
        rain_drops.append({
            "x": random.randint(0, w),
            "y": random.randint(-h // 4, 0),
            "speed": random.randint(18, 35),
            "length": random.randint(15, 32),
        })

    for drop in rain_drops:
        drop["y"] += drop["speed"]
        drop["x"] -= 3

        cv2.line(
            frame,
            (int(drop["x"]), int(drop["y"])),
            (
                int(drop["x"] + 3),
                int(drop["y"] + drop["length"]),
            ),
            (255, 210, 160),
            2,
            cv2.LINE_AA,
        )

    rain_drops[:] = [
        drop for drop in rain_drops
        if drop["y"] < h + 40
    ]

    return frame


def draw_heart(img, cx, cy, size, color):
    points = []

    for t in np.linspace(0, 2 * math.pi, 40):
        x = 16 * math.sin(t) ** 3
        y = (
            13 * math.cos(t)
            - 5 * math.cos(2 * t)
            - 2 * math.cos(3 * t)
            - math.cos(4 * t)
        )
        points.append([
            cx + x * size / 16,
            cy - y * size / 16,
        ])

    cv2.fillPoly(
        img,
        [np.array(points, dtype=np.int32)],
        color,
        lineType=cv2.LINE_AA,
    )


def effect_love(frame):
    h, w = frame.shape[:2]

    tint = np.full_like(frame, (120, 60, 255))
    frame = cv2.addWeighted(frame, 0.85, tint, 0.15, 0)

    for _ in range(2):
        hearts.append({
            "x": random.randint(0, w),
            "y": h + 30,
            "size": random.randint(18, 50),
            "speed": random.uniform(2.5, 6.0),
            "phase": random.uniform(0, 6.28),
            "color": random.choice([
                (120, 80, 255),
                (180, 105, 255),
                (147, 20, 255),
                (200, 130, 255),
            ]),
        })

    layer = frame.copy()

    for heart in hearts:
        heart["y"] -= heart["speed"]
        sway = math.sin(time.time() * 3 + heart["phase"]) * 20

        draw_heart(
            layer,
            heart["x"] + sway,
            heart["y"],
            heart["size"],
            heart["color"],
        )

    frame = cv2.addWeighted(layer, 0.8, frame, 0.2, 0)

    hearts[:] = [
        heart for heart in hearts
        if heart["y"] > -60
    ]

    return frame


def effect_disco(frame):
    h, w = frame.shape[:2]
    t = time.time()

    hue = (t * 1.5) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 1, 1)

    flash = np.full_like(
        frame,
        (int(b * 255), int(g * 255), int(r * 255)),
    )

    beat = math.sin(t * 22) > 0
    frame = cv2.addWeighted(
        frame,
        0.55 if beat else 0.8,
        flash,
        0.45 if beat else 0.2,
        0,
    )

    beams = np.zeros_like(frame)
    beam_count = 6

    for i in range(beam_count):
        x0 = int(w * (i + 0.5) / beam_count)
        x1 = x0 + int(math.sin(t * 4 + i) * w * 0.25)

        r, g, b = colorsys.hsv_to_rgb(
            (hue + i / beam_count) % 1.0,
            1,
            1,
        )
        color = (int(b * 255), int(g * 255), int(r * 255))

        triangle = np.array([
            [x0, 0],
            [x1 - 70, h],
            [x1 + 70, h],
        ], dtype=np.int32)

        cv2.fillPoly(beams, [triangle], color)

    frame = cv2.addWeighted(frame, 1.0, beams, 0.35, 0)

    for _ in range(25):
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        radius = random.randint(2, 6)

        cv2.circle(
            frame,
            (cx, cy),
            radius,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )

    cv2.circle(
        frame,
        (w // 2, 40),
        30,
        (230, 230, 230),
        -1,
        cv2.LINE_AA,
    )

    for _ in range(8):
        angle = random.uniform(0, 6.28)
        radius = random.randint(0, 24)

        cv2.circle(
            frame,
            (
                int(w // 2 + math.cos(angle) * radius),
                int(40 + math.sin(angle) * radius),
            ),
            3,
            (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
            ),
            -1,
            cv2.LINE_AA,
        )

    return frame


def effect_snow(frame):
    """Efek salju yang bergerak lebih cepat saat telapak terbuka."""
    h, w = frame.shape[:2]

    tint = np.full_like(frame, (115, 75, 35))
    frame = cv2.addWeighted(frame, 0.88, tint, 0.12, 0)

    spawn_count = max(1, min(3, w // 700))

    for _ in range(spawn_count):
        snowflakes.append({
            "x": random.uniform(0, w),
            "y": random.uniform(-h, 0),
            # Sebelumnya 0.003–0.009; sekarang lebih cepat.
            "speed": random.uniform(0.04, 0.07) * h,
            "size": random.randint(1, 3),
            "phase": random.uniform(0, 6.28),
            "phase_speed": random.uniform(0.03, 0.08),
            "drift": random.uniform(-1.2, 1.2),
        })

    snow_layer = np.zeros_like(frame)
    alive = []

    for flake in snowflakes:
        flake["y"] += flake["speed"]
        flake["x"] += flake["drift"] + math.sin(flake["phase"]) * 0.5
        flake["phase"] += flake["phase_speed"]

        if flake["x"] < -5:
            flake["x"] = w + 5
        elif flake["x"] > w + 5:
            flake["x"] = -5

        x = int(flake["x"])
        y = int(flake["y"])
        radius = flake["size"]

        if -5 <= y <= h + 5:
            cv2.circle(
                snow_layer,
                (x, y),
                radius,
                (220, 235, 255),
                -1,
                cv2.LINE_AA,
            )

            if radius >= 3:
                cv2.line(
                    snow_layer,
                    (x - radius * 2, y),
                    (x + radius * 2, y),
                    (200, 225, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.line(
                    snow_layer,
                    (x, y - radius * 2),
                    (x, y + radius * 2),
                    (200, 225, 255),
                    1,
                    cv2.LINE_AA,
                )

        if flake["y"] < h + 10:
            alive.append(flake)

    snowflakes[:] = alive

    glow = cv2.GaussianBlur(snow_layer, (0, 0), sigmaX=2.0)
    frame = cv2.addWeighted(frame, 1.0, glow, 0.25, 0)
    frame = cv2.addWeighted(frame, 1.0, snow_layer, 0.75, 0)

    return frame


def effect_celebration(frame):
    """Efek confetti yang bergerak lebih cepat saat jempol ke atas."""
    h, w = frame.shape[:2]

    warm_tint = np.full_like(frame, (35, 45, 85))
    frame = cv2.addWeighted(frame, 0.96, warm_tint, 0.04, 0)

    spawn_count = max(2, min(7, w // 300))
    palette = [
        (0, 255, 255),
        (255, 80, 255),
        (0, 180, 255),
        (100, 255, 80),
        (255, 180, 40),
        (255, 255, 255),
    ]

    for _ in range(spawn_count):
        confetti.append({
            "x": random.uniform(0, w),
            "y": random.uniform(-h, 0),
            # Gerak samping juga sedikit dipercepat.
            "vx": random.uniform(-4.0, 4.0),
            # Sebelumnya 0.004–0.012; sekarang lebih cepat.
            "vy": random.uniform(0.025, 0.045) * h,
            "size": random.uniform(4, 9),
            "angle": random.uniform(0, 2 * math.pi),
            "spin": random.uniform(-0.18, 0.18),
            "phase": random.uniform(0, 2 * math.pi),
            "color": random.choice(palette),
        })

    confetti_layer = np.zeros_like(frame)
    alive = []

    for piece in confetti:
        piece["x"] += piece["vx"] + math.sin(piece["phase"]) * 0.8
        piece["y"] += piece["vy"]
        piece["angle"] += piece["spin"]
        piece["phase"] += 0.08

        x = piece["x"]
        y = piece["y"]
        size = piece["size"]
        angle = piece["angle"]

        if -20 <= x <= w + 20 and -20 <= y <= h + 20:
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)

            ux = cos_a * size
            uy = sin_a * size
            vx = -sin_a * size * 0.45
            vy = cos_a * size * 0.45

            points = np.array([
                [x - ux - vx, y - uy - vy],
                [x + ux - vx, y + uy - vy],
                [x + ux + vx, y + uy + vy],
                [x - ux + vx, y - uy + vy],
            ], dtype=np.int32)

            cv2.fillConvexPoly(
                confetti_layer,
                points,
                piece["color"],
                lineType=cv2.LINE_AA,
            )

        if piece["y"] < h + 30:
            alive.append(piece)

    confetti[:] = alive

    return cv2.addWeighted(frame, 1.0, confetti_layer, 0.85, 0)


def effect_laser(frame, hands, w, h):
    """Laser dan spotlight mengikuti ujung telunjuk."""
    now = time.time()
    glow = np.zeros_like(frame)
    laser_rays = []

    for hand_index, lm in enumerate(hands):
        if not is_pointing(lm, w, h):
            continue

        tip = px(lm, 8, w, h)
        pip = px(lm, 6, w, h)
        direction = tip - pip
        length = float(np.linalg.norm(direction))

        if length < 1:
            direction = tip - px(lm, 5, w, h)
            length = float(np.linalg.norm(direction))

        if length < 1:
            direction = tip - px(lm, 0, w, h)
            length = float(np.linalg.norm(direction))

        if length < 1:
            direction = np.array([0.0, -1.0], dtype=np.float32)
            length = 1.0

        direction = direction / length

        start = (int(round(tip[0])), int(round(tip[1])))
        reach = max(w, h) * 1.5
        end = (
            int(round(tip[0] + direction[0] * reach)),
            int(round(tip[1] + direction[1] * reach)),
        )

        hue = (now * 0.15 + hand_index * 0.35) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
        color = (int(b * 255), int(g * 255), int(r * 255))

        beam_width = max(8, int(min(w, h) * 0.018))
        spot_radius = max(15, int(min(w, h) * 0.035))

        cv2.line(
            glow,
            start,
            end,
            color,
            beam_width,
            cv2.LINE_AA,
        )
        cv2.circle(
            glow,
            start,
            spot_radius,
            color,
            -1,
            cv2.LINE_AA,
        )

        laser_rays.append((start, end, color, beam_width))

    if not laser_rays:
        return frame

    blur_size = max(4.0, min(w, h) * 0.014)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=blur_size)
    frame = cv2.addWeighted(frame, 1.0, glow, 0.70, 0)

    pulse = 11 + int(4 * (0.5 + 0.5 * math.sin(now * 8)))

    for start, end, color, beam_width in laser_rays:
        cv2.line(
            frame,
            start,
            end,
            color,
            max(2, beam_width // 5),
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            start,
            end,
            (235, 250, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.circle(
            frame,
            start,
            pulse,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.circle(
            frame,
            start,
            4,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )

    return frame


EFFECTS = {
    "rain": effect_rain,
    "love": effect_love,
    "disco": effect_disco,
    "thumbs_up": effect_celebration,
    "open_palm": effect_snow,
}

LABELS = {
    "rain": "Jempol ke bawah -> HUJAN",
    "love": "Love -> LOVE",
    "disco": "Rock -> DISKO",
    "laser": "Telunjuk lurus -> LASER",
    "thumbs_up": "Jempol ke atas -> CONFETTI",
    "open_palm": "Telapak terbuka -> SALJU",
}


def draw_hand(frame, lm, w, h):
    points = [
        (int(point.x * w), int(point.y * h))
        for point in lm
    ]

    for a, b in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[a],
            points[b],
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    for point in points:
        cv2.circle(
            frame,
            point,
            4,
            (0, 0, 255),
            -1,
            cv2.LINE_AA,
        )


def main():
    try:
        ensure_model()
    except Exception as error:
        print(f"Gagal menyiapkan model MediaPipe: {error}")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        cap.release()
        print("Kamera tidak bisa dibuka. Cek apakah kamera dipakai aplikasi lain.")
        return

    history = deque(maxlen=6)
    last_stable = None

    start_time = time.monotonic()
    last_timestamp_ms = -1

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=MODEL_PATH,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.6,
    )

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as hands:
            while True:
                ok, frame = cap.read()

                if not ok:
                    print("Frame kamera tidak dapat dibaca.")
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                now = time.monotonic()
                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int((now - start_time) * 1000),
                )
                last_timestamp_ms = timestamp_ms

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = hands.detect_for_video(mp_image, timestamp_ms)
                hand_list = result.hand_landmarks or []

                detected = detect_gesture(hand_list, w, h)
                history.append(detected)

                common, count = Counter(history).most_common(1)[0]
                stable = common if count >= 4 else None

                # Bersihkan partikel saat berganti gestur.
                if stable != last_stable:
                    clear_effect_particles()
                    last_stable = stable

                if stable == "laser":
                    frame = effect_laser(frame, hand_list, w, h)
                elif stable in EFFECTS:
                    frame = EFFECTS[stable](frame)

                # Gambar landmark di atas efek.
                for lm in hand_list:
                    draw_hand(frame, lm, w, h)

                text = LABELS.get(
                    stable,
                    "Tunjukkan gestur: laser / jempol / telapak / love / rock",
                )

                cv2.putText(
                    frame,
                    text,
                    (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    text,
                    (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("Gesture Effects (q = keluar)", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()