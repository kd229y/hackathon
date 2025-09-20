#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Voice-Controlled Mouse System

This script enables voice commands to control mouse actions using speech recognition.

VOICE COMMANDS:
- "click" / "left click": Perform left mouse click
- "double click": Perform double left mouse click  
- "right click": Perform right mouse click
- "move left" / "go left": Move mouse to left side of screen
- "move right" / "go right": Move mouse to right side of screen
- "move up" / "go up": Move mouse to top of screen
- "move down" / "go down": Move mouse to bottom of screen
- "center" / "go center": Move mouse to center of screen
- "scroll up": Scroll up on page
- "scroll down": Scroll down on page
- "stop listening": Stop voice control
- "start listening": Resume voice control

USAGE:
- Basic voice control: python speech.py
- Custom microphone: python speech.py --microphone 1
- List available commands: python speech.py --list-commands
- Adjust sensitivity: python speech.py --threshold 0.8

REQUIREMENTS:
- pip install speechrecognition pyaudio pyttsx3 pyautogui
"""

import argparse
import threading
import time
import queue
import sys
from typing import Dict, Callable, Optional, List
import warnings
warnings.filterwarnings("ignore")

# Speech and audio libraries
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    print("[error] SpeechRecognition not found.")
    print("        Install with: pip install speechrecognition")
    SPEECH_RECOGNITION_AVAILABLE = False
    sr = None

try:
    import pyaudio
    MICROPHONE_AVAILABLE = True
except ImportError:
    print("[error] PyAudio not found.")
    print("        Install with: pip install pyaudio")
    MICROPHONE_AVAILABLE = False
    pyaudio = None

try:
    import pyttsx3
    TEXT_TO_SPEECH_AVAILABLE = True
except ImportError:
    print("[warn] pyttsx3 not found. Voice feedback will be disabled.")
    print("       Install with: pip install pyttsx3")
    TEXT_TO_SPEECH_AVAILABLE = False
    pyttsx3 = None

# Mouse control library
try:
    import pyautogui
    pyautogui.FAILSAFE = True  # Move mouse to corner to stop
    pyautogui.PAUSE = 0.1  # Small pause between actions
    MOUSE_CONTROL_AVAILABLE = True
except ImportError:
    print("[error] pyautogui not found.")
    print("        Install with: pip install pyautogui")
    MOUSE_CONTROL_AVAILABLE = False
    pyautogui = None

# Check if all required libraries are available
ALL_DEPENDENCIES_AVAILABLE = (
    SPEECH_RECOGNITION_AVAILABLE and 
    MICROPHONE_AVAILABLE and 
    MOUSE_CONTROL_AVAILABLE
)

if not ALL_DEPENDENCIES_AVAILABLE:
    print("\n[error] Missing required dependencies. Please install:")
    print("        pip install speechrecognition pyaudio pyautogui")
    if not TEXT_TO_SPEECH_AVAILABLE:
        print("        pip install pyttsx3  # Optional: for voice feedback")

# ---------- Voice Control Classes ----------
class VoiceMouseController:
    """Manages voice-to-mouse-action mappings with speech recognition."""
    
    def __init__(self, enable_voice_feedback: bool = True, confidence_threshold: float = 0.8):
        if not ALL_DEPENDENCIES_AVAILABLE:
            raise RuntimeError("Required dependencies not available")
            
        self.confidence_threshold = confidence_threshold
        self.enable_voice_feedback = enable_voice_feedback and TEXT_TO_SPEECH_AVAILABLE
        self.listening = False
        self.paused = False
        
        # Get screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()
        
        # Initialize speech recognition
        self.recognizer = sr.Recognizer()
        try:
            self.microphone = sr.Microphone()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize microphone: {e}")
        
        # Initialize text-to-speech
        if self.enable_voice_feedback:
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 200)  # Speed of speech
            self.tts_engine.setProperty('volume', 0.7)  # Volume level
        
        # Command queue for threading
        self.command_queue = queue.Queue()
        
        # Voice command mappings (multiple ways to say the same thing)
        self.voice_commands: Dict[str, Callable] = {
            # Click commands
            "click": self.left_click,
            "left click": self.left_click,
            "tap": self.left_click,
            
            "double click": self.double_click,
            "double tap": self.double_click,
            
            "right click": self.right_click,
            "context menu": self.right_click,
            
            # Movement commands
            "move left": self.move_mouse_left,
            "go left": self.move_mouse_left,
            "left side": self.move_mouse_left,
            
            "move right": self.move_mouse_right,
            "go right": self.move_mouse_right,
            "right side": self.move_mouse_right,
            
            "move up": self.move_mouse_up,
            "go up": self.move_mouse_up,
            "top": self.move_mouse_up,
            
            "move down": self.move_mouse_down,
            "go down": self.move_mouse_down,
            "bottom": self.move_mouse_down,
            
            "center": self.move_mouse_center,
            "go center": self.move_mouse_center,
            "middle": self.move_mouse_center,
            
            # Scroll commands
            "scroll up": self.scroll_up,
            "page up": self.scroll_up,
            
            "scroll down": self.scroll_down,
            "page down": self.scroll_down,
            
            # Control commands
            "stop listening": self.pause_listening,
            "pause": self.pause_listening,
            
            "start listening": self.resume_listening,
            "resume": self.resume_listening,
            "continue": self.resume_listening,
        }
        
        # Calibrate microphone
        self._calibrate_microphone()
    
    def _calibrate_microphone(self):
        """Calibrate microphone for ambient noise."""
        try:
            print("[info] Calibrating microphone for ambient noise...")
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=2)
            print("[info] Microphone calibrated successfully.")
        except Exception as e:
            print(f"[warn] Failed to calibrate microphone: {e}")
    
    def _speak(self, text: str):
        """Use text-to-speech to provide voice feedback."""
        if self.enable_voice_feedback and TEXT_TO_SPEECH_AVAILABLE:
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as e:
                print(f"[warn] TTS error: {e}")
    
    # Mouse Action Functions
    def left_click(self):
        """Perform left mouse click."""
        pyautogui.click()
        print("[action] Left click executed")
        self._speak("Click")
    
    def double_click(self):
        """Perform double left mouse click."""
        pyautogui.doubleClick()
        print("[action] Double click executed")
        self._speak("Double click")
    
    def right_click(self):
        """Perform right mouse click."""
        pyautogui.rightClick()
        print("[action] Right click executed")
        self._speak("Right click")
    
    def move_mouse_left(self):
        """Move mouse to left side of screen."""
        pyautogui.moveTo(50, self.screen_height // 2, duration=0.5)
        print("[action] Mouse moved to left side")
        self._speak("Moving left")
    
    def move_mouse_right(self):
        """Move mouse to right side of screen."""
        pyautogui.moveTo(self.screen_width - 50, self.screen_height // 2, duration=0.5)
        print("[action] Mouse moved to right side")
        self._speak("Moving right")
    
    def move_mouse_up(self):
        """Move mouse to top of screen."""
        pyautogui.moveTo(self.screen_width // 2, 50, duration=0.5)
        print("[action] Mouse moved to top")
        self._speak("Moving up")
    
    def move_mouse_down(self):
        """Move mouse to bottom of screen."""
        pyautogui.moveTo(self.screen_width // 2, self.screen_height - 50, duration=0.5)
        print("[action] Mouse moved to bottom")
        self._speak("Moving down")
    
    def move_mouse_center(self):
        """Move mouse to center of screen."""
        pyautogui.moveTo(self.screen_width // 2, self.screen_height // 2, duration=0.5)
        print("[action] Mouse moved to center")
        self._speak("Centering")
    
    def scroll_up(self):
        """Scroll up."""
        pyautogui.scroll(3)
        print("[action] Scrolled up")
        self._speak("Scroll up")
    
    def scroll_down(self):
        """Scroll down."""
        pyautogui.scroll(-3)
        print("[action] Scrolled down")
        self._speak("Scroll down")
    
    def pause_listening(self):
        """Pause voice recognition."""
        self.paused = True
        print("[action] Voice control paused")
        self._speak("Voice control paused")
    
    def resume_listening(self):
        """Resume voice recognition."""
        self.paused = False
        print("[action] Voice control resumed")
        self._speak("Voice control resumed")
    
    def get_available_commands(self) -> Dict[str, str]:
        """Return available voice commands for display."""
        command_groups = {}
        for command, func in self.voice_commands.items():
            func_name = func.__name__
            if func_name not in command_groups:
                command_groups[func_name] = []
            command_groups[func_name].append(command)
        return command_groups
    
    def listen_for_commands(self):
        """Listen for voice commands in a continuous loop."""
        print("[info] Starting voice recognition...")
        print("[info] Say 'stop listening' to pause, 'start listening' to resume")
        print("[info] Press Ctrl+C to quit")
        
        self.listening = True
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        while self.listening:
            if self.paused:
                time.sleep(0.5)
                continue
                
            try:
                # Listen for audio with timeout
                with self.microphone as source:
                    # Adjust for ambient noise periodically
                    if consecutive_errors == 0:
                        self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                    
                    print("[listening] Waiting for command...")
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=3)
                
                # Recognize speech using Google Speech Recognition
                try:
                    command_text = self.recognizer.recognize_google(audio).lower()
                    print(f"[heard] '{command_text}'")
                    
                    # Process the command
                    self._process_voice_command(command_text)
                    consecutive_errors = 0
                    
                except sr.UnknownValueError:
                    # Speech was unclear
                    consecutive_errors += 1
                    if consecutive_errors <= 2:  # Only show first few unclear messages
                        print("[info] Could not understand audio, try again")
                    
                except sr.RequestError as e:
                    print(f"[error] Could not request results from speech service: {e}")
                    consecutive_errors += 1
                    
            except sr.WaitTimeoutError:
                # No speech detected within timeout - this is normal
                consecutive_errors = 0
                pass
                
            except KeyboardInterrupt:
                print("\n[info] Stopping voice control...")
                break
                
            except Exception as e:
                print(f"[error] Unexpected error: {e}")
                consecutive_errors += 1
                
            # If too many consecutive errors, take a longer break
            if consecutive_errors >= max_consecutive_errors:
                print("[warn] Too many errors, taking a break...")
                time.sleep(2)
                consecutive_errors = 0
        
        self.listening = False
        print("[info] Voice recognition stopped")
    
    def _process_voice_command(self, command_text: str):
        """Process recognized voice command and execute corresponding action."""
        # Check for exact matches first
        if command_text in self.voice_commands:
            try:
                self.voice_commands[command_text]()
                return
            except Exception as e:
                print(f"[error] Failed to execute command '{command_text}': {e}")
                return
        
        # Check for partial matches (command contains the key phrase)
        for voice_command, action_func in self.voice_commands.items():
            if voice_command in command_text:
                try:
                    action_func()
                    return
                except Exception as e:
                    print(f"[error] Failed to execute command '{voice_command}': {e}")
                    return
        
        # No match found
        print(f"[info] Unknown command: '{command_text}'")
        self._speak("Unknown command")
    
    def stop_listening(self):
        """Stop the voice recognition loop."""
        self.listening = False
        
    def start_background_listening(self):
        """Start listening in a background thread."""
        if not self.listening:
            listening_thread = threading.Thread(target=self.listen_for_commands, daemon=True)
            listening_thread.start()
            return listening_thread
        return None


# ---------- Utility Functions ----------
def list_microphones():
    """List available microphone devices."""
    if not MICROPHONE_AVAILABLE:
        print("[error] PyAudio not available - cannot list microphones")
        return
    
    print("Available microphone devices:")
    for i, microphone in enumerate(sr.Microphone.list_microphone_names()):
        print(f"  {i}: {microphone}")


def test_microphone(device_index: Optional[int] = None):
    """Test microphone input by recording a short phrase."""
    if not ALL_DEPENDENCIES_AVAILABLE:
        print("[error] Required dependencies not available")
        return
    
    try:
        recognizer = sr.Recognizer()
        
        # Validate microphone device index
        if device_index is not None:
            available_mics = sr.Microphone.list_microphone_names()
            if device_index >= len(available_mics) or device_index < 0:
                print(f"[error] Invalid microphone device index: {device_index}")
                print(f"[info] Available indices: 0-{len(available_mics)-1}")
                list_microphones()
                return
            
            print(f"[info] Using microphone {device_index}: {available_mics[device_index]}")
            try:
                microphone = sr.Microphone(device_index=device_index)
            except Exception as e:
                print(f"[error] Failed to initialize microphone {device_index}: {e}")
                print("[info] This device may not be a valid input microphone")
                return
        else:
            print("[info] Using default microphone")
            try:
                microphone = sr.Microphone()
            except Exception as e:
                print(f"[error] Failed to initialize default microphone: {e}")
                return
        
        if microphone is None:
            print("[error] Failed to initialize microphone")
            return
        
        # Test if microphone can be opened
        try:
            with microphone as source:
                pass
        except Exception as e:
            print(f"[error] Cannot access microphone: {e}")
            print("[info] This device may be in use, not connected, or not an input device")
            return
        
        print("[info] Testing microphone... Say something!")
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=3)
        
        print("[info] Processing audio...")
        text = recognizer.recognize_google(audio)
        print(f"[success] Heard: '{text}'")
        
    except sr.UnknownValueError:
        print("[warn] Could not understand the audio")
    except sr.RequestError as e:
        print(f"[error] Could not request results: {e}")
    except sr.WaitTimeoutError:
        print("[warn] No speech detected within timeout")
    except OSError as e:
        print(f"[error] Microphone access error: {e}")
        print("[info] Try checking microphone permissions or using a different device index")
    except Exception as e:
        print(f"[error] Test failed: {e}")
        print("[info] Try listing available microphones with --list-microphones")


# ---------- Main Function ----------
def main():
    parser = argparse.ArgumentParser(description="Voice-Controlled Mouse System")
    parser.add_argument("--list-commands", action="store_true", 
                        help="List available voice commands and exit")
    parser.add_argument("--list-microphones", action="store_true",
                        help="List available microphone devices and exit") 
    parser.add_argument("--test-microphone", type=int, nargs="?", const=-1,
                        help="Test microphone (optionally specify device index)")
    parser.add_argument("--microphone", type=int, default=None,
                        help="Microphone device index to use")
    parser.add_argument("--no-voice-feedback", action="store_true",
                        help="Disable voice feedback (TTS)")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="Confidence threshold for command recognition (default 0.8)")
    
    args = parser.parse_args()
    
    # Handle utility functions
    if args.list_microphones:
        list_microphones()
        return
    
    if args.test_microphone is not None:
        device_index = None if args.test_microphone == -1 else args.test_microphone
        test_microphone(device_index)
        return
    
    # Check dependencies
    if not ALL_DEPENDENCIES_AVAILABLE:
        print("\n[error] Cannot start voice control - missing dependencies")
        return
    
    try:
        # Initialize voice controller
        enable_feedback = not args.no_voice_feedback
        controller = VoiceMouseController(
            enable_voice_feedback=enable_feedback,
            confidence_threshold=args.threshold
        )
        
        # Set custom microphone if specified
        if args.microphone is not None:
            try:
                controller.microphone = sr.Microphone(device_index=args.microphone)
                print(f"[info] Using microphone device {args.microphone}")
            except Exception as e:
                print(f"[warn] Could not use microphone {args.microphone}: {e}")
                print("[info] Using default microphone")
        
        # List commands if requested
        if args.list_commands:
            print("\nAvailable voice commands:")
            commands = controller.get_available_commands()
            for action, command_list in commands.items():
                print(f"\n{action.replace('_', ' ').title()}:")
                for cmd in command_list:
                    print(f"  - '{cmd}'")
            return
        
        # Start voice control
        print("\n" + "="*60)
        print("🎤 VOICE-CONTROLLED MOUSE SYSTEM")
        print("="*60)
        print("\nSay any of these commands:")
        print("• 'click' or 'left click' - Left mouse click")
        print("• 'double click' - Double mouse click") 
        print("• 'right click' - Right mouse click")
        print("• 'move left/right/up/down' - Move mouse to screen edges")
        print("• 'center' - Move mouse to center")
        print("• 'scroll up/down' - Scroll page")
        print("• 'stop listening' - Pause voice control")
        print("• 'start listening' - Resume voice control")
        print("\nPress Ctrl+C to quit")
        print("="*60 + "\n")
        
        # Start listening for commands
        controller.listen_for_commands()
        
    except KeyboardInterrupt:
        print("\n[info] Voice control stopped by user")
    except Exception as e:
        print(f"\n[error] Voice control failed: {e}")


if __name__ == "__main__":
    main()
