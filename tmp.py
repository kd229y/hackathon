#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MediaPipe Tasks Gesture Recognizer with Mouse Control

This script combines MediaPipe gesture recognition with mouse control actions:

GESTURE MAPPINGS:
- Pointing_Up: Move mouse to top of screen
- Victory (✌️): Double-click
- Thumb_Up (👍): Left-click  
- Thumb_Down (👎): Right-click
- Open_Palm (✋): Move mouse to center
- Closed_Fist (✊): Move mouse to left edge
- ILoveYou (🤟): Move mouse to right edge

USAGE:
- Basic webcam: python tmp.py
- Without mouse control: python tmp.py --no-mouse
- Custom confidence: python tmp.py --confidence 0.8
- Custom cooldown: python tmp.py --cooldown 2.0
- List gestures: python tmp.py --list-gestures

SAFETY: 
- Move mouse to top-left corner to emergency stop
- 1.5 second cooldown prevents accidental rapid actions
- 70% confidence threshold ensures accurate detection
"""

import argparse
import os
import time
import tempfile
import pathlib
import requests
import cv2
import numpy as np
import threading
from typing import Dict, Callable, Optional

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Mouse control library
try:
    import pyautogui
    pyautogui.FAILSAFE = True  # Move mouse to corner to stop
    pyautogui.PAUSE = 0.1  # Small pause between actions
    MOUSE_CONTROL_AVAILABLE = True
except ImportError:
    print("[warn] pyautogui not found. Mouse control will be disabled.")
    print("       Install with: pip install pyautogui")
    MOUSE_CONTROL_AVAILABLE = False
    pyautogui = None

# ---------- Config ----------
DEFAULT_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                     "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task")

# ---------- Mouse Control Classes ----------
class GestureActionManager:
    """Manages gesture-to-mouse-action mappings with cooldown system."""
    
    def __init__(self, cooldown_seconds: float = 1.5, confidence_threshold: float = 0.7):
        self.cooldown_seconds = cooldown_seconds
        self.confidence_threshold = confidence_threshold
        self.last_action_time: Dict[str, float] = {}
        self.screen_width, self.screen_height = pyautogui.size() if MOUSE_CONTROL_AVAILABLE else (1920, 1080)
        
        # Default gesture mappings
        self.gesture_actions: Dict[str, Callable] = {
            "Pointing_Up": self.move_mouse_up,
            "Victory": self.double_click,
            "Thumb_Up": self.left_click,
            "Thumb_Down": self.right_click,
            "Open_Palm": self.move_mouse_center,
            "Closed_Fist": self.move_mouse_left,
            "ILoveYou": self.move_mouse_right,
            # Add more mappings as needed
        }
        
    def can_execute_action(self, gesture_name: str) -> bool:
        """Check if enough time has passed since last action for this gesture."""
        current_time = time.time()
        last_time = self.last_action_time.get(gesture_name, 0)
        return current_time - last_time > self.cooldown_seconds
    
    def execute_action(self, gesture_name: str, confidence: float) -> bool:
        """Execute mouse action for gesture if conditions are met."""
        if not MOUSE_CONTROL_AVAILABLE:
            return False
            
        if confidence < self.confidence_threshold:
            return False
            
        if not self.can_execute_action(gesture_name):
            return False
            
        action_func = self.gesture_actions.get(gesture_name)
        if action_func:
            try:
                action_func()
                self.last_action_time[gesture_name] = time.time()
                print(f"[action] Executed {gesture_name} -> {action_func.__name__}")
                return True
            except Exception as e:
                print(f"[error] Failed to execute {gesture_name}: {e}")
        return False
    
    # Mouse Action Functions
    def move_mouse_left(self):
        """Move mouse to leftmost side of screen."""
        pyautogui.moveTo(50, self.screen_height // 2, duration=0.5)
    
    def move_mouse_right(self):
        """Move mouse to rightmost side of screen."""
        pyautogui.moveTo(self.screen_width - 50, self.screen_height // 2, duration=0.5)
        
    def move_mouse_up(self):
        """Move mouse to top of screen."""
        pyautogui.moveTo(self.screen_width // 2, 50, duration=0.5)
        
    def move_mouse_down(self):
        """Move mouse to bottom of screen."""
        pyautogui.moveTo(self.screen_width // 2, self.screen_height - 50, duration=0.5)
        
    def move_mouse_center(self):
        """Move mouse to center of screen."""
        pyautogui.moveTo(self.screen_width // 2, self.screen_height // 2, duration=0.5)
    
    def left_click(self):
        """Perform left mouse click."""
        pyautogui.click()
        
    def double_click(self):
        """Perform double left mouse click."""
        pyautogui.doubleClick()
        
    def right_click(self):
        """Perform right mouse click."""
        pyautogui.rightClick()
        
    def scroll_up(self):
        """Scroll up."""
        pyautogui.scroll(3)
        
    def scroll_down(self):
        """Scroll down."""
        pyautogui.scroll(-3)
        
    def drag_left(self):
        """Drag from center to left."""
        center_x, center_y = self.screen_width // 2, self.screen_height // 2
        pyautogui.dragTo(center_x - 200, center_y, duration=0.8, button='left')
        
    def drag_right(self):
        """Drag from center to right."""
        center_x, center_y = self.screen_width // 2, self.screen_height // 2
        pyautogui.dragTo(center_x + 200, center_y, duration=0.8, button='left')
    
    def get_available_gestures(self) -> Dict[str, str]:
        """Return available gesture mappings for display."""
        return {gesture: func.__name__ for gesture, func in self.gesture_actions.items()}
    
    def add_custom_mapping(self, gesture_name: str, action_func: Callable):
        """Add or update a custom gesture mapping."""
        self.gesture_actions[gesture_name] = action_func
        
    def remove_mapping(self, gesture_name: str):
        """Remove a gesture mapping."""
        if gesture_name in self.gesture_actions:
            del self.gesture_actions[gesture_name]

# ---------- Download helper ----------
def ensure_model(model_path: str | None) -> str:
    if model_path and os.path.isfile(model_path):
        return model_path
    # download to cache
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

# ---------- Drawing ----------
def draw_landmarks_and_connectors(img_bgr: np.ndarray, hand_landmarks):
    """Draw hand landmarks and connections on BGR image."""
    if not hand_landmarks:
        return
        
    h, w = img_bgr.shape[:2]
    
    # Hand connection indices (MediaPipe hand model)
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
        (5, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
        (9, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
        (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (0, 17)  # Palm
    ]
    
    for lm_list in hand_landmarks:
        # Convert normalized coordinates to pixel coordinates
        points = []
        for lm in lm_list:
            x = int(lm.x * w)
            y = int(lm.y * h)
            points.append((x, y))
        
        # Draw connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(img_bgr, points[start_idx], points[end_idx], (0, 255, 0), 2)
        
        # Draw landmarks
        for point in points:
            cv2.circle(img_bgr, point, 4, (0, 0, 255), -1)
            cv2.circle(img_bgr, point, 4, (255, 255, 255), 1)

def overlay_text(img_bgr: np.ndarray, lines: list[str], origin=(10, 30)):
    x, y = origin
    for i, t in enumerate(lines):
        cv2.putText(img_bgr, t, (x, y + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

# ---------- Image demo ----------
def run_on_images(recognizer: vision.GestureRecognizer, image_paths: list[str]):
    for p in image_paths:
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            print(f"[warn] cannot read image: {p}")
            continue

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = recognizer.recognize(mp_image)

        # Draw landmarks
        if result.hand_landmarks:
            draw_landmarks_and_connectors(img_bgr, result.hand_landmarks)

        # Prepare text (use top-1 gesture if exists)
        if result.gestures and len(result.gestures[0]) > 0:
            best = result.gestures[0][0]  # top-1 for first hand
            name = best.category_name
            score = best.score * 100.0
            handed = (result.handedness[0][0].display_name
                      if result.handedness and result.handedness[0] else "?")
            overlay_text(img_bgr, [
                f"Gesture: {name}",
                f"Confidence: {score:.2f}%",
                f"Handedness: {handed}",
            ])
        else:
            overlay_text(img_bgr, ["No gesture"])

        cv2.imshow("Gesture Image Demo", img_bgr)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyAllWindows()

# ---------- Webcam demo ----------
def run_webcam(recognizer: vision.GestureRecognizer, cam_index: int = 0, enable_mouse_control: bool = True, 
               confidence_threshold: float = 0.7, cooldown_seconds: float = 1.5):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[error] cannot open camera index {cam_index}")
        print(" - Windows WSL 多半無法直接存取攝影機；可在原生 Windows/Python 執行，或使用 USB 直通的 VM/Linux。")
        return

    # Initialize gesture action manager
    action_manager = GestureActionManager(cooldown_seconds, confidence_threshold) if enable_mouse_control else None
    
    if action_manager and MOUSE_CONTROL_AVAILABLE:
        print("[info] Mouse control enabled. Available gestures:")
        for gesture, action in action_manager.get_available_gestures().items():
            print(f"  {gesture} -> {action}")
        print("[info] Move mouse to top-left corner to emergency stop.")
    elif enable_mouse_control and not MOUSE_CONTROL_AVAILABLE:
        print("[warn] Mouse control requested but pyautogui not available.")
    
    last_ts = 0
    print("[info] press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[warn] empty frame.")
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # monotonic timestamp in ms
        ts_ms = int(time.time() * 1000)
        if ts_ms <= last_ts:
            ts_ms = last_ts + 1
        last_ts = ts_ms

        result = recognizer.recognize_for_video(mp_image, ts_ms)

        # Draw landmarks
        if result.hand_landmarks:
            draw_landmarks_and_connectors(frame, result.hand_landmarks)

        # Overlay gesture text (top-1 of first hand)
        action_executed = False
        if result.gestures and len(result.gestures[0]) > 0:
            best = result.gestures[0][0]
            name = best.category_name
            score = best.score * 100.0
            handed = (result.handedness[0][0].display_name
                      if result.handedness and result.handedness[0] else "?")
            
            # Execute mouse action if enabled
            if action_manager:
                action_executed = action_manager.execute_action(name, best.score)
            
            # Prepare display text
            status_text = " [EXECUTED]" if action_executed else ""
            overlay_text(frame, [
                f"Gesture: {name}{status_text}",
                f"Confidence: {score:.2f}%",
                f"Handedness: {handed}",
            ])
            
            # Show available actions on frame
            if action_manager:
                available_actions = action_manager.get_available_gestures()
                action_lines = [f"Controls: {name} -> {action}" for name, action in list(available_actions.items())[:3]]
                overlay_text(frame, action_lines, origin=(10, frame.shape[0] - 100))
        else:
            overlay_text(frame, ["No gesture"])
            if action_manager:
                overlay_text(frame, ["Mouse control ready"], origin=(10, frame.shape[0] - 30))

        cv2.imshow("Gesture Webcam Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="MediaPipe Tasks Gesture Recognizer with Mouse Control (Python)")
    parser.add_argument("--model", type=str, default=None, help="Path to gesture_recognizer.task")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--images", type=str, nargs="*", help="Image paths (png/jpg)")
    parser.add_argument("--no-mouse", action="store_true", help="Disable mouse control")
    parser.add_argument("--confidence", type=float, default=0.7, help="Confidence threshold for gesture actions (default 0.7)")
    parser.add_argument("--cooldown", type=float, default=1.5, help="Cooldown between actions in seconds (default 1.5)")
    parser.add_argument("--list-gestures", action="store_true", help="List available gesture mappings and exit")
    args = parser.parse_args()
    
    # List gestures and exit if requested
    if args.list_gestures:
        if MOUSE_CONTROL_AVAILABLE:
            temp_manager = GestureActionManager()
            print("Available gesture mappings:")
            for gesture, action in temp_manager.get_available_gestures().items():
                print(f"  {gesture} -> {action}")
        else:
            print("Mouse control not available (pyautogui not installed)")
        return

    model_path = ensure_model(args.model)

    base = python.BaseOptions(model_asset_path=model_path)
    # We'll create one recognizer for IMAGE mode (for photos) and another for VIDEO mode (webcam),
    # because switching running_mode at runtime is heavier than keeping two instances.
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

    # Demo 1: images (if provided)
    if args.images:
        # expand globs
        paths = []
        for p in args.images:
            paths.extend([str(x) for x in pathlib.Path().glob(p)] if any(c in p for c in "*?[]") else [p])
        run_on_images(img_recognizer, paths)

    # Demo 2: webcam
    enable_mouse = not args.no_mouse
    run_webcam(vid_recognizer, cam_index=args.camera, enable_mouse_control=enable_mouse, 
               confidence_threshold=args.confidence, cooldown_seconds=args.cooldown)

if __name__ == "__main__":
    main()
