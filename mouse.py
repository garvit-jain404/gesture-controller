import math
import os
import time
import traceback
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pycaw.pycaw import AudioUtilities

# Disable PyAutoGUI's built-in pause and corner failsafe for smooth real-time tracking
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

# --- AUDIO SETUP (Windows Pycaw) ---
volume = AudioUtilities.GetSpeakers().EndpointVolume

# --- SCREEN & TRACKPAD SETUP ---
SCREEN_W, SCREEN_H = pyautogui.size()
CAM_W, CAM_H = 1280, 720     # Wide horizontal camera capture
PAD_X, PAD_Y = 16, 16        # Active rectangle covering the full camera view
MOUSE_SENSITIVITY = 1.65     # >1.0 increases cursor travel speed per hand movement
SMOOTHING = 2.2              # Higher = smoother cursor, lower = faster response
DEADZONE = 1.2               # Pixels of micro-jitter to ignore
PALM_TOGGLE_SECONDS = 1.0    # Hold open palm (all 5 fingers spread) to pause/resume

# --- MEDIAPIPE HAND LANDMARKER SETUP (Tasks API) ---
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
if not os.path.exists(model_path):
    print("Downloading hand tracking model (approx 8 MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download complete!")

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.60,
    min_tracking_confidence=0.60,
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),                  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),                  # Index
    (5, 9), (9, 10), (10, 11), (11, 12),             # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),           # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky & Palm
]

WINDOW_NAME = "Dual-Hand Mouse & Volume Controller"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 720, 405)
cv2.moveWindow(WINDOW_NAME, 20, 20)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

# Mouse state variables
prev_x, prev_y = float(SCREEN_W // 2), float(SCREEN_H // 2)
cursor_initialized = False
mouse_paused = False
is_dragging = False
drag_start_time = 0.0
prev_pinch_right = False
last_right_click_time = 0.0
scroll_anchor_y: int | None = None
palm_hold_start: float | None = None
palm_toggled_this_hold = False
topmost_enabled = True

# Volume state variables
vol_locked = False
prev_left_two_fingers = False
last_vol_toggle_time = 0.0
vol_percent = int(round(volume.GetMasterVolumeLevelScalar() * 100))


def _dist2d(lm_list, a: int, b: int) -> float:
    return math.hypot(lm_list[a][1] - lm_list[b][1], lm_list[a][2] - lm_list[b][2])


def _dist3d(lm_list, a: int, b: int) -> float:
    return math.sqrt(
        (lm_list[a][1] - lm_list[b][1]) ** 2
        + (lm_list[a][2] - lm_list[b][2]) ** 2
        + (lm_list[a][3] - lm_list[b][3]) ** 2
    )


def get_fingers_up(lm_list) -> tuple[list[bool], float]:
    """3D rotation-invariant finger check (works vertically, horizontally, and tilted)."""
    palm_size = max(_dist3d(lm_list, 0, 9), 15.0)

    # Thumb extended away from pinky knuckle
    thumb_up = _dist3d(lm_list, 4, 17) > _dist3d(lm_list, 3, 17) * 1.15
    fingers = [thumb_up]

    # Index (8), Middle (12), Ring (16), Pinky (20): 3D tip further from wrist than PIP joint
    for tip_id, pip_id in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        fingers.append(_dist3d(lm_list, tip_id, 0) > _dist3d(lm_list, pip_id, 0) * 1.12)

    return fingers, palm_size


def map_to_screen(fx: float, fy: float, w: int, h: int) -> tuple[float, float]:
    """Map camera fingertip coordinates inside the full-screen box to monitor coordinates."""
    raw_nx = float(np.interp(fx, (PAD_X, max(PAD_X + 1, w - PAD_X)), (0.0, 1.0)))
    raw_ny = float(np.interp(fy, (PAD_Y, max(PAD_Y + 1, h - PAD_Y)), (0.0, 1.0)))
    sens_nx = float(np.clip(0.5 + (raw_nx - 0.5) * MOUSE_SENSITIVITY, 0.0, 1.0))
    sens_ny = float(np.clip(0.5 + (raw_ny - 0.5) * MOUSE_SENSITIVITY, 0.0, 1.0))
    return 1.0 + sens_nx * (SCREEN_W - 3), 1.0 + sens_ny * (SCREEN_H - 3)


def move_cursor_smooth(fx: float, fy: float, w: int, h: int) -> None:
    """Smoothly move the OS cursor to follow fingertip (fx, fy)."""
    global prev_x, prev_y, cursor_initialized
    target_x, target_y = map_to_screen(fx, fy, w, h)

    if not cursor_initialized:
        prev_x, prev_y = target_x, target_y
        cursor_initialized = True

    curr_x = prev_x + (target_x - prev_x) / SMOOTHING
    curr_y = prev_y + (target_y - prev_y) / SMOOTHING

    if math.hypot(curr_x - prev_x, curr_y - prev_y) > DEADZONE:
        pyautogui.moveTo(int(curr_x), int(curr_y))
        prev_x, prev_y = curr_x, curr_y


try:
    while cap.isOpened():
        success, img = cap.read()
        if not success:
            break

        # Flip horizontally for natural mirror interaction
        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)

        # Draw active rectangle covering the whole screen
        cv2.rectangle(img, (PAD_X, PAD_Y), (w - PAD_X, h - PAD_Y), (255, 0, 255), 2)

        right_hand_seen = False
        left_hand_seen = False
        now = time.time()
        mouse_status = "MOUSE PAUSED" if mouse_paused else "MOUSE READY"
        mouse_status_color = (0, 0, 255) if mouse_paused else (0, 255, 0)

        if results.hand_landmarks and results.handedness:
            for hand_lms, handedness in zip(results.hand_landmarks, results.handedness):
                if not handedness:
                    continue

                # On horizontally flipped mirror frame, swap MediaPipe label to match physical hand
                raw_label = handedness[0].category_name
                label = "Left" if raw_label == "Right" else "Right"

                # Extract coordinates: [id, x, y, z_scaled] and draw hand skeleton
                lm = []
                for idx, pt in enumerate(hand_lms):
                    cx_pt, cy_pt = int(pt.x * w), int(pt.y * h)
                    lm.append([idx, cx_pt, cy_pt, pt.z * w])
                    cv2.circle(img, (cx_pt, cy_pt), 4, (255, 255, 255), cv2.FILLED)

                for start_idx, end_idx in HAND_CONNECTIONS:
                    pt1 = (lm[start_idx][1], lm[start_idx][2])
                    pt2 = (lm[end_idx][1], lm[end_idx][2])
                    cv2.line(img, pt1, pt2, (200, 200, 200), 2)

                fingers, palm_size = get_fingers_up(lm)

                # =========================================================
                # LEFT HAND: SYSTEM VOLUME CONTROLLER (2-Finger Lock Toggle)
                # =========================================================
                if label == "Left":
                    left_hand_seen = True
                    x1, y1 = lm[4][1], lm[4][2]   # Thumb tip
                    x2, y2 = lm[8][1], lm[8][2]   # Index tip
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    # Toggle volume lock on rising edge of 2 fingers (Index + Middle up, Ring + Pinky down)
                    two_fingers_up = fingers[1] and fingers[2] and (not fingers[3]) and (not fingers[4])
                    if two_fingers_up and not prev_left_two_fingers and (now - last_vol_toggle_time) > 0.6:
                        vol_locked = not vol_locked
                        last_vol_toggle_time = now
                    prev_left_two_fingers = two_fingers_up

                    if vol_locked:
                        cv2.putText(img, "VOL LOCKED (2 Fingers to Unlock)", (30, 45),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
                    elif two_fingers_up:
                        cv2.putText(img, "VOL LOCKING...", (30, 45),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                    else:
                        ratio = _dist2d(lm, 4, 8) / max(palm_size, 1.0)
                        vol_percent = int(np.interp(ratio, [0.25, 1.65], [0, 100]))
                        try:
                            volume.SetMasterVolumeLevelScalar(vol_percent / 100.0, None)
                        except Exception:
                            pass

                        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.circle(img, (cx, cy), 8, (0, 255, 0), cv2.FILLED)
                        cv2.putText(img, "VOL EDIT (2 Fingers to Lock)", (30, 45),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                # =========================================================
                # RIGHT HAND: VIRTUAL MOUSE CONTROLLER
                # =========================================================
                elif label == "Right":
                    right_hand_seen = True
                    ix, iy = lm[8][1], lm[8][2]     # Index fingertip (cursor + left pinch)
                    mx, my = lm[12][1], lm[12][2]   # Middle fingertip (right pinch)
                    tx, ty = lm[4][1], lm[4][2]     # Thumb tip
                    ay = lm[9][2]                   # Palm center Y for scroll mode

                    thumb_up, index_up, middle_up, ring_up, pinky_up = fingers
                    pinch_thresh = palm_size * 0.36
                    pinch_left = _dist3d(lm, 8, 4) < pinch_thresh
                    pinch_right = _dist3d(lm, 12, 4) < pinch_thresh

                    # ---------------------------------------------------------
                    # 6. PAUSE / RESUME: Hold Open Palm (all 5 fingers spread) ~1s
                    # ---------------------------------------------------------
                    open_palm_spread = all(fingers) and (_dist2d(lm, 4, 20) > palm_size * 1.15)
                    if open_palm_spread:
                        scroll_anchor_y = None
                        if is_dragging:
                            pyautogui.mouseUp()
                            is_dragging = False
                        if palm_hold_start is None:
                            palm_hold_start = now
                            palm_toggled_this_hold = False
                        held = now - palm_hold_start
                        progress = min(1.0, held / PALM_TOGGLE_SECONDS)

                        # Progress bar for 1s hold toggle
                        cv2.rectangle(img, (w - 280, 62), (w - 40, 76), (255, 255, 255), 1)
                        cv2.rectangle(img, (w - 280, 62), (w - 280 + int(240 * progress), 76), (0, 215, 255), cv2.FILLED)
                        mouse_status = "HOLD PALM TO RESUME..." if mouse_paused else "HOLD PALM TO PAUSE..."
                        mouse_status_color = (0, 215, 255)

                        if held >= PALM_TOGGLE_SECONDS and not palm_toggled_this_hold:
                            mouse_paused = not mouse_paused
                            palm_toggled_this_hold = True
                            cursor_initialized = False
                    else:
                        palm_hold_start = None
                        palm_toggled_this_hold = False

                        if mouse_paused:
                            mouse_status = "MOUSE PAUSED (Open Palm 1s)"
                            mouse_status_color = (0, 0, 255)
                            prev_pinch_right = False
                        else:
                            # ---------------------------------------------------------
                            # 2 & 5. LEFT CLICK (quick pinch) & DRAG AND DROP (hold pinch)
                            # ---------------------------------------------------------
                            if pinch_left:
                                scroll_anchor_y = None
                                if not is_dragging:
                                    pyautogui.mouseDown()
                                    is_dragging = True
                                    drag_start_time = now
                                # Brief 0.12s click stabilization before dragging smoothly
                                if (now - drag_start_time) >= 0.12:
                                    move_cursor_smooth(ix, iy, w, h)
                                    mouse_status = "DRAG & DROP"
                                else:
                                    mouse_status = "LEFT CLICK"
                                mouse_status_color = (0, 255, 0)
                                cv2.circle(img, ((ix + tx) // 2, (iy + ty) // 2), 12, (0, 255, 0), cv2.FILLED)
                            else:
                                if is_dragging:
                                    pyautogui.mouseUp()
                                    is_dragging = False

                                # ---------------------------------------------------------
                                # 3. RIGHT CLICK: Quick Middle + Thumb pinch
                                # ---------------------------------------------------------
                                if pinch_right:
                                    scroll_anchor_y = None
                                    if not prev_pinch_right and (now - last_right_click_time) > 0.35:
                                        pyautogui.rightClick()
                                        last_right_click_time = now
                                    mouse_status = "RIGHT CLICK"
                                    mouse_status_color = (0, 255, 255)
                                    cv2.circle(img, ((mx + tx) // 2, (my + ty) // 2), 12, (0, 255, 255), cv2.FILLED)

                                # ---------------------------------------------------------
                                # 4. SCROLL MODE (Dedicated): Index + Middle extended together
                                # ---------------------------------------------------------
                                elif index_up and middle_up and not ring_up and not pinky_up:
                                    if scroll_anchor_y is None:
                                        scroll_anchor_y = ay
                                    dy = scroll_anchor_y - ay  # Positive = moved hand upward
                                    cv2.line(img, (w - 180, scroll_anchor_y), (w - 40, scroll_anchor_y), (255, 255, 0), 2)
                                    cv2.circle(img, (ix, iy), 8, (255, 255, 0), cv2.FILLED)
                                    cv2.circle(img, (mx, my), 8, (255, 255, 0), cv2.FILLED)

                                    if dy > 22:
                                        scroll_amt = int(min(120, max(20, (dy - 22) * 1.4)))
                                        pyautogui.scroll(scroll_amt)
                                        mouse_status = "SCROLL UP"
                                    elif dy < -22:
                                        scroll_amt = int(min(120, max(20, (-dy - 22) * 1.4)))
                                        pyautogui.scroll(-scroll_amt)
                                        mouse_status = "SCROLL DOWN"
                                    else:
                                        mouse_status = "SCROLL MODE"
                                    mouse_status_color = (255, 255, 0)

                                # ---------------------------------------------------------
                                # 1. MOVE CURSOR: Index extended, other fingers folded/relaxed
                                # ---------------------------------------------------------
                                elif index_up and not middle_up:
                                    scroll_anchor_y = None
                                    move_cursor_smooth(ix, iy, w, h)
                                    cv2.circle(img, (ix, iy), 10, (255, 0, 255), cv2.FILLED)
                                    mouse_status = "MOVE CURSOR"
                                    mouse_status_color = (255, 0, 255)
                                else:
                                    scroll_anchor_y = None
                                    mouse_status = "MOUSE IDLE (Point Index)"
                                    mouse_status_color = (200, 200, 200)

                            prev_pinch_right = pinch_right

        if not left_hand_seen:
            prev_left_two_fingers = False

        if not right_hand_seen:
            palm_hold_start = None
            palm_toggled_this_hold = False
            prev_pinch_right = False
            scroll_anchor_y = None
            cursor_initialized = False
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False

        # --- ON-SCREEN MOUSE MODE INDICATOR ---
        cv2.putText(img, mouse_status, (w - 340, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, mouse_status_color, 2)

        # --- ON-SCREEN VOLUME BAR HUD ---
        vol_color = (0, 165, 255) if vol_locked else (0, 255, 0)
        bar_top = int(h * 0.22)
        bar_bottom = int(h * 0.80)
        bar_y = int(np.interp(vol_percent, [0, 100], [bar_bottom, bar_top]))
        cv2.rectangle(img, (30, bar_top), (56, bar_bottom), vol_color, 2)
        cv2.rectangle(img, (30, bar_y), (56, bar_bottom), vol_color, cv2.FILLED)
        vol_tag = f"{vol_percent}% LOCKED" if vol_locked else f"{vol_percent}%"
        cv2.putText(img, vol_tag, (22, bar_bottom + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, vol_color, 2)

        cv2.putText(
            img,
            "1-Finger: Move | Index+Thumb: Click/Drag | Middle+Thumb: Right Click | 2-Finger: Scroll | Open Palm 1s: Pause | q: Quit",
            (24, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (220, 220, 220),
            1,
        )

        cv2.imshow(WINDOW_NAME, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("t"):
            topmost_enabled = not topmost_enabled
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1 if topmost_enabled else 0)
except Exception:
    traceback.print_exc()
finally:
    if is_dragging:
        pyautogui.mouseUp()
    cap.release()
    cv2.destroyAllWindows()
