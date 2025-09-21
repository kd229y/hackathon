#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MediaPipe Tasks Gesture Recognizer — Custom Mouse Control
(relative move + ClosedFist prelock-with-change + center hotkey + favorites TODO)

Rules (2025-09-21):
1) Closed_Fist（鎖定 + 變更觸發）：
   - 手勢持續 1s → 進入 prelock（忽略其他手勢）
   - 立刻「記錄一次」拇指起始方向 (2→4, ±35° 才算有效；若無效就等待有效)
   - 鎖定期間只看拇指方向：只有當目前方向 ≠ 起始方向，且穩定 1s，
     才執行：移到該邊緣 → 『雙擊』 → 回原位 → 自動解除鎖定
   - 因此要觸發「起始方向」的邊緣動作，必須先把拇指轉到其他方向再回來

2) Open_Palm：雙擊（cooldown 防抖）

3) Pointing_Up：以食指尖（lm8）相對位移移動滑鼠（moveRel）

4) Victory：mouseDown 持續，並以 lm8 相對位移移動（拖曳），結束自動 mouseUp

5) Thumb_Down：游標回螢幕中心

6) ILoveYou（Love）— TODO：快捷（點擊特定座標），預設關閉

Args:
--camera, --confidence (default 0.55), --cooldown, --no-mouse
"""

import argparse
import os
import time
import tempfile
import pathlib
import requests
import cv2
import numpy as np
import math
from typing import Dict, Optional, List, Tuple

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -------- Mouse control ----------
try:
    import pyautogui
    pyautogui.FAILSAFE = True      # Move to top-left to abort
    pyautogui.PAUSE = 0.02
    MOUSE_CONTROL_AVAILABLE = True
except ImportError:
    print("[warn] pyautogui not found. Mouse control disabled.")
    print("       Install: pip install pyautogui")
    pyautogui = None
    MOUSE_CONTROL_AVAILABLE = False

DEFAULT_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                     "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task")

# ---------- Quick-launch (Love) TODO scaffolding ----------
ENABLE_QUICKLAUNCH = False  # set True to enable
# Fill your favorite clickable points here (x,y) in pixels
QUICK_POINTS: List[Tuple[int, int]] = [
    # (100, 1050), (180, 1050),  # example
]

def quick_favorites_action(screen_w: int, screen_h: int) -> str:
    if not MOUSE_CONTROL_AVAILABLE:
        return "Love(TODO): pyautogui not available"
    if not ENABLE_QUICKLAUNCH:
        return "Love(TODO): disabled (set ENABLE_QUICKLAUNCH=True)"
    if not QUICK_POINTS:
        return "Love(TODO): QUICK_POINTS is empty"
    cur = pyautogui.position()
    for (x, y) in QUICK_POINTS:
        px = int(max(0, min(screen_w - 1, x)))
        py = int(max(0, min(screen_h - 1, y)))
        pyautogui.moveTo(px, py, duration=0.05)
        pyautogui.click()
        time.sleep(0.05)
    pyautogui.moveTo(cur.x, cur.y, duration=0.05)
    return "Love: quick-launch executed"

# ---------- Download helper ----------
def ensure_model(model_path: Optional[str]) -> str:
    if model_path and os.path.isfile(model_path):
        return model_path
    cache_dir = os.path.join(tempfile.gettempdir(), "mp_tasks_models")
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, "gesture_recognizer.task")
    if not os.path.exists(dst):
        print(f"[info] downloading model → {dst}")
        r = requests.get(DEFAULT_MODEL_URL, timeout=60)
        r.raise_for_status()
        with open(dst, "wb") as f:
            f.write(r.content)
    return dst

# ---------- Drawing helpers ----------
def draw_landmarks_and_connectors(img_bgr, hand_landmarks):
    if not hand_landmarks:
        return
    h, w = img_bgr.shape[:2]
    HAND_CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),
        (0,17)
    ]
    for lm_list in hand_landmarks:
        pts = [(int(lm.x*w), int(lm.y*h)) for lm in lm_list]
        for a,b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(img_bgr, pts[a], pts[b], (0,255,0), 2)
        for p in pts:
            cv2.circle(img_bgr, p, 4, (0,0,255), -1)
            cv2.circle(img_bgr, p, 4, (255,255,255), 1)

def overlay_text(img_bgr, lines, origin=(10, 30)):
    x, y = origin
    for i, t in enumerate(lines):
        cv2.putText(img_bgr, t, (x, y + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

# ---------- Direction helpers (Closed_Fist flow uses thumb dir) ----------
DIR_ANGLES = {"RIGHT": 0.0, "DOWN": 90.0, "LEFT": 180.0, "UP": -90.0}

def angle_deg(vx: float, vy: float) -> float:
    # Screen: +x right, +y down
    return math.degrees(math.atan2(vy, vx))

def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d

def classify_dir_by_angle(vx: float, vy: float, tol_deg: float = 35.0) -> Optional[str]:
    if (vx*vx + vy*vy) < 1e-8:
        return None
    a = angle_deg(vx, vy)
    for name, ref in DIR_ANGLES.items():
        if angle_diff(a, ref) <= tol_deg:
            return name
    return None

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# ---------- Per-hand state ----------
class HandState:
    def __init__(self, screen_w, screen_h, confidence_threshold=0.55, cooldown=1.5):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.conf_th = confidence_threshold
        self.cooldown = cooldown

        self.last_gesture = None
        self.last_change_t = 0.0

        # (Closed_Fist flow, originally Open_Palm)
        self.open_start_t = None
        self.dir_name = None            # current classified dir (string)
        self.dir_start_t = None         # when current dir started
        self.did_open_action = False
        self.saved_mouse_pos = None

        # Closed_Fist prelock (temporary lock to ignore other gestures)
        self.prelock = False
        self.lock_baseline_dir = None   # 起始拇指方向（鎖定當下第一次有效方向）

        # Drag state (Victory)
        self.dragging = False

        # Double click cooldown
        self.last_doubleclick_t = 0.0

        # Relative movement cache (index fingertip)
        self.prev_idx_norm = None  # (x,y) in [0,1]

    def update_last(self, gname, now):
        # ✅ 在鎖定期間忽略手勢變更（避免抖動解鎖）
        if self.prelock:
            return
        if gname != self.last_gesture:
            # 不在這裡解鎖；解鎖只在流程完成或你設計的逾時處理
            # 若上一手勢是 Closed_Fist，離開時清理流程狀態（僅在非 prelock）
            if self.last_gesture == "Closed_Fist":
                self.prelock = False
                self.lock_baseline_dir = None
                self.reset_open_palm()
            self.last_gesture = gname
            self.last_change_t = now
            self.prev_idx_norm = None  # reset rel-move anchor on gesture change

    # ---------- Relative move by index fingertip (lm8) ----------
    def move_rel_by_index(self, lm8, smooth=False) -> str:
        if not MOUSE_CONTROL_AVAILABLE:
            return "rel-move: pyautogui not available"
        x = clamp(lm8.x, 0.0, 1.0)
        y = clamp(lm8.y, 0.0, 1.0)
        if self.prev_idx_norm is None:
            self.prev_idx_norm = (x, y)
            return "rel-move: primed"
        px, py = self.prev_idx_norm
        dx_norm = x - px
        dy_norm = y - py
        self.prev_idx_norm = (x, y)
        dx = dx_norm * self.screen_w
        dy = dy_norm * self.screen_h
        # deadzone to reduce jitter
        if abs(dx) < 1 and abs(dy) < 1:
            return "rel-move: tiny delta"
        if smooth:
            cur = pyautogui.position()
            pyautogui.moveTo(cur.x + dx, cur.y + dy, duration=0.02)
        else:
            pyautogui.moveRel(dx, dy)
        return f"rel-move: ({dx:.1f},{dy:.1f})"

    # ---------- Closed_Fist flow (prelock + baseline + change-only trigger + edge DOUBLE-click) ----------
    def handle_closed_fist_flow(self, lm2, lm4, now, hold_sec=1.0, dir_hold_sec=1.0, tol_deg=35.0):
        """
        - 手勢持續 hold_sec 後 → 進入 prelock（忽略其他手勢）
        - 進入鎖定後：先記錄一次「起始拇指方向」(lock_baseline_dir)；若角度無效則等待到有效為止
        - 之後只有當「目前方向 ≠ 起始方向」，且該方向穩定 dir_hold_sec 時，才執行：
            移到邊緣 → doubleClick → 回原位 → 解除鎖定 + 重置
        """
        if not MOUSE_CONTROL_AVAILABLE:
            return None

        # init at first detection
        if self.open_start_t is None:
            self.open_start_t = now
            self.dir_name = None
            self.dir_start_t = None
            self.did_open_action = False
            self.saved_mouse_pos = pyautogui.position()

        # First stage: gesture hold
        held = now - self.open_start_t
        if held < hold_sec:
            return f"ClosedFist: holding... {hold_sec - held:.2f}s"

        # Enter prelock after hold to avoid other gestures
        if not self.prelock:
            self.prelock = True
            self.dir_name = None
            self.dir_start_t = None
            self.lock_baseline_dir = None  # baseline will be captured as soon as we have a valid dir

        # Direction from thumb vector (2→4)
        vx = lm4.x - lm2.x
        vy = lm4.y - lm2.y
        cur_dir = classify_dir_by_angle(vx, vy, tol_deg=tol_deg)

        # If baseline not set yet, set it when we first have a valid direction
        if self.lock_baseline_dir is None:
            if cur_dir is None:
                return "ClosedFist: waiting valid baseline dir (±35°)"
            self.lock_baseline_dir = cur_dir
            self.dir_name = None       # force next branch to re-stabilize when it changes
            self.dir_start_t = None
            return f"ClosedFist: baseline set -> {self.lock_baseline_dir}"

        # If current dir invalid -> no progress, wait
        if cur_dir is None:
            self.dir_name = None
            self.dir_start_t = None
            return "ClosedFist: dir out of ±35° (no action)"

        # Only react when direction changed from baseline
        if cur_dir == self.lock_baseline_dir:
            # Still baseline -> no action; keep waiting for a direction change
            self.dir_name = None
            self.dir_start_t = None
            return f"ClosedFist: waiting change (baseline={self.lock_baseline_dir})"

        # Direction changed away from baseline -> need stability timer
        if self.dir_name != cur_dir:
            self.dir_name = cur_dir
            self.dir_start_t = now

        stable = now - self.dir_start_t if self.dir_start_t else 0.0
        if stable < dir_hold_sec:
            return f"ClosedFist: changed to {self.dir_name}, stabilizing {dir_hold_sec - stable:.2f}s"

        # Execute once: edge DOUBLE-click then return; unlock immediately
        if not self.did_open_action:
            cx, cy = self.saved_mouse_pos
            if cur_dir == "UP":
                pyautogui.moveTo(self.screen_w // 2, 50, duration=0.05)
            elif cur_dir == "DOWN":
                pyautogui.moveTo(self.screen_w // 2, self.screen_h - 50, duration=0.05)
            elif cur_dir == "LEFT":
                pyautogui.moveTo(50, self.screen_h // 2, duration=0.05)
            elif cur_dir == "RIGHT":
                pyautogui.moveTo(self.screen_w - 50, self.screen_h // 2, duration=0.05)
            pyautogui.doubleClick()
            pyautogui.moveTo(cx, cy, duration=0.05)

            self.did_open_action = True
            # auto unlock and reset
            self.prelock = False
            self.lock_baseline_dir = None
            self.reset_open_palm()
            return f"ClosedFist-flow: doubleClick to {cur_dir} and return (unlocked)"

        return f"ClosedFist-flow: action done ({self.dir_name})"

    def reset_open_palm(self):
        self.open_start_t = None
        self.dir_name = None
        self.dir_start_t = None
        self.did_open_action = False
        self.saved_mouse_pos = None

    # ---------- Double click w/ cooldown ----------
    def maybe_double_click(self, now) -> bool:
        if not MOUSE_CONTROL_AVAILABLE:
            return False
        if now - self.last_doubleclick_t >= self.cooldown:
            pyautogui.doubleClick()
            self.last_doubleclick_t = now
            return True
        return False

    # ---------- Drag management ----------
    def ensure_drag(self, want_drag: bool):
        if not MOUSE_CONTROL_AVAILABLE:
            return
        if want_drag and not self.dragging:
            pyautogui.mouseDown()
            self.dragging = True
        elif (not want_drag) and self.dragging:
            pyautogui.mouseUp()
            self.dragging = False

# ---------- Webcam loop ----------
def run_webcam(recognizer, cam_index: int = 0, enable_mouse_control: bool = True,
               confidence_threshold: float = 0.55, cooldown_seconds: float = 1.5):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[error] cannot open camera index {cam_index}")
        print(" - Tip: Run on native OS or a VM with USB passthrough.")
        return

    screen_w, screen_h = (pyautogui.size() if MOUSE_CONTROL_AVAILABLE else (1920, 1080))
    hand_states: Dict[str, HandState] = {
        "Left":  HandState(screen_w, screen_h, confidence_threshold, cooldown_seconds),
        "Right": HandState(screen_w, screen_h, confidence_threshold, cooldown_seconds),
    }

    print("[info] press 'q' to quit.")
    last_ts = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[warn] empty frame.")
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(time.time() * 1000)
        if ts_ms <= last_ts:
            ts_ms = last_ts + 1
        last_ts = ts_ms

        result = recognizer.recognize_for_video(mp_image, ts_ms)

        if result.hand_landmarks:
            draw_landmarks_and_connectors(frame, result.hand_landmarks)

        info_lines = []
        now = time.time()
        seen_hands = set()

        if result.gestures and result.handedness:
            for hand_idx, (gestures_for_hand, handedness_for_hand) in enumerate(
                zip(result.gestures, result.handedness)
            ):
                if not (gestures_for_hand and handedness_for_hand):
                    continue

                best = gestures_for_hand[0]
                name = best.category_name  # "Pointing_Up","Victory","Thumb_Down","ILoveYou","Closed_Fist","Open_Palm"
                conf = best.score
                handed = handedness_for_hand[0].display_name  # "Left"/"Right"
                seen_hands.add(handed)

                hs = hand_states.get(handed)
                if hs is None:
                    continue

                hs.update_last(name, now)
                lms = result.hand_landmarks[hand_idx] if result.hand_landmarks else None

                status = ""
                # ✅ 若已鎖定：一律持續跑 Closed_Fist 的流程（不看手勢名與信心）
                if hs.prelock and lms:
                    lm2, lm4 = lms[2], lms[4]
                    status = hs.handle_closed_fist_flow(lm2, lm4, now, hold_sec=1.0, dir_hold_sec=1.0, tol_deg=35.0)
                    info_lines.append(status)
                    continue

                if conf >= confidence_threshold and lms:
                    # Pointing_Up => relative move
                    if name == "Pointing_Up":
                        hs.ensure_drag(False)
                        lm8 = lms[8]
                        status = hs.move_rel_by_index(lm8, smooth=True)
                        hs.reset_open_palm()

                    # Victory => drag + relative move
                    elif name == "Victory":
                        lm8 = lms[8]
                        hs.ensure_drag(True)
                        status = hs.move_rel_by_index(lm8, smooth=True)
                        hs.reset_open_palm()

                    # Closed_Fist => prelock + baseline + change-only trigger + edge DOUBLE-click + return
                    elif name == "Closed_Fist":
                        lm2, lm4 = lms[2], lms[4]
                        status = hs.handle_closed_fist_flow(lm2, lm4, now, hold_sec=1.0, dir_hold_sec=1.0, tol_deg=35.0)

                    # Open_Palm => plain doubleClick (cooldown)
                    elif name == "Open_Palm":
                        hs.ensure_drag(False)
                        hs.reset_open_palm()
                        if hs.maybe_double_click(now):
                            status = f"{handed}: Open_Palm -> doubleClick"
                        else:
                            status = f"{handed}: Open_Palm (cooldown)"

                    # Thumb_Down => recenter
                    elif name == "Thumb_Down":
                        hs.ensure_drag(False)
                        hs.reset_open_palm()
                        if MOUSE_CONTROL_AVAILABLE:
                            pyautogui.moveTo(hs.screen_w // 2, hs.screen_h // 2, duration=0.05)
                            status = f"{handed}: Thumb_Down -> recenter"
                        else:
                            status = f"{handed}: Thumb_Down (no pyautogui)"

                    # ILoveYou => favorites TODO
                    elif name == "ILoveYou":
                        hs.ensure_drag(False)
                        hs.reset_open_palm()
                        status = quick_favorites_action(hs.screen_w, hs.screen_h)

                    else:
                        hs.ensure_drag(False)
                        hs.reset_open_palm()
                        status = f"{handed}: {name} (no action)"

                else:
                    # below confidence or missing landmarks
                    # ✅ 鎖定中不要重置流程狀態
                    if not hs.prelock:
                        hs.ensure_drag(False)
                        hs.reset_open_palm()
                    status = f"{handed}: {name} ({conf*100:.1f}% < thresh)"
                info_lines.append(status)

        # Release dragging for hands not seen this frame
        for handed, hs in hand_states.items():
            if handed not in seen_hands:
                hs.ensure_drag(False)

        # HUD
        if info_lines:
            overlay_text(frame, info_lines)
        else:
            overlay_text(frame, ["No gestures detected"])

        helper = [
            "PointingUp -> rel-move; Victory -> drag+rel-move; ThumbDown -> recenter",
            "ClosedFist: 1s hold -> prelock -> set baseline dir -> change-only(±35°,1s) -> edge DOUBLE-click & return",
            "OpenPalm -> doubleClick; ILoveYou -> TODO quick-launch (disabled)",
            f"Confidence ≥ {confidence_threshold:.2f}; doubleClick cooldown={cooldown_seconds:.1f}s",
            "Failsafe: move mouse to top-left corner"
        ]
        overlay_text(frame, helper, origin=(10, frame.shape[0] - 130))

        cv2.imshow("Gesture Webcam Demo (Custom Rules)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ensure mouseUp on exit
    for hs in hand_states.values():
        hs.ensure_drag(False)

    cap.release()
    cv2.destroyAllWindows()

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(
        description="Gesture → Mouse 控制 (相對座標版)\n"
                    "Rules:\n"
                    "  Closed_Fist : 1s hold → prelock → 設定起始拇指方向 → 方向變更(±35°,1s)才觸發 → 邊緣『雙擊』&返回\n"
                    "  Open_Palm   : 雙擊（cooldown 防抖）\n"
                    "  Pointing_Up : 食指相對位移移動滑鼠\n"
                    "  Victory     : 食指相對位移 + 拖曳 (按住左鍵)\n"
                    "  Thumb_Down  : 游標回螢幕中心\n"
                    "  ILoveYou    : TODO 快捷 (預設關閉，修改程式開啟)\n"
                    "\nTips:\n"
                    "  - Move mouse 到左上角可緊急停用 (pyautogui FAILSAFE)\n"
                    "  - Confidence 門檻太低會誤判，建議 0.55~0.7\n",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("--model", type=str, default=None,
                        help="Path to gesture_recognizer.task (若省略會自動下載到暫存)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam index (default 0)")
    parser.add_argument("--images", type=str, nargs="*",
                        help="測試單張圖片 (png/jpg)")
    parser.add_argument("--no-mouse", action="store_true",
                        help="只顯示偵測結果，不控制滑鼠")
    parser.add_argument("--confidence", type=float, default=0.55,
                        help="手勢動作信心門檻 (default 0.55)")
    parser.add_argument("--cooldown", type=float, default=1.5,
                        help="Open_Palm/Closed_Fist 的雙擊防抖秒數 (default 1.5)")

    args = parser.parse_args()

    model_path = ensure_model(args.model)

    base = python.BaseOptions(model_asset_path=model_path)
    img_options = vision.GestureRecognizerOptions(
        base_options=base,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    vid_options = vision.GestureRecognizerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    img_recognizer = vision.GestureRecognizer.create_from_options(img_options)
    vid_recognizer = vision.GestureRecognizer.create_from_options(vid_options)

    # Optional images demo
    if args.images:
        paths = []
        for p in args.images:
            paths.extend([str(x) for x in pathlib.Path().glob(p)] if any(c in p for c in "*?[]") else [p])
        for path in paths:
            img_bgr = cv2.imread(path)
            if img_bgr is None:
                print(f"[warn] cannot read image: {path}")
                continue
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = img_recognizer.recognize(mp_image)
            if result.hand_landmarks:
                draw_landmarks_and_connectors(img_bgr, result.hand_landmarks)
            cv2.imshow("Gesture Image Demo", img_bgr)
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q'):
                break
        cv2.destroyAllWindows()

    if not args.no_mouse and not MOUSE_CONTROL_AVAILABLE:
        print("[warn] Mouse control requested but pyautogui not available.")
    run_webcam(vid_recognizer, cam_index=args.camera, enable_mouse_control=not args.no_mouse,
               confidence_threshold=args.confidence, cooldown_seconds=args.cooldown)

if __name__ == "__main__":
    main()
