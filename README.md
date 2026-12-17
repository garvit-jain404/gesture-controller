# Gesture Controller

A real-time, dual-hand virtual mouse and Windows system volume controller built with Python, OpenCV, and the MediaPipe Tasks API (`HandLandmarker`).

## Features

- **Dual-hand tracking** with 3D rotation-invariant finger detection (works upright, tilted, or sideways)
- **Palm-size normalized** pinch and volume thresholds so controls stay consistent across distances
- **Smoothed cursor mapping** with configurable sensitivity and micro-jitter deadzone
- **Live HUD overlay** with volume bar, active mode status, and hold-to-pause progress bar
- **Automatic model download** — fetches `hand_landmarker.task` (~8 MB) on first run if not present locally

## Requirements

- **OS:** Windows (system volume control uses `pycaw`)
- **Python:** 3.10+
- Working webcam

## Installation & Usage

```bash
git clone [https://github.com/garvit-jain404/gesture-controller.git](https://github.com/garvit-jain404/gesture-controller.git)
cd gesture-controller
pip install -r requirements.txt
python mouse.py
```

On the first run, the script automatically downloads the MediaPipe `hand_landmarker.task` model into the project folder (requires internet once).

> **Note:** `pyautogui.FAILSAFE` is disabled for smooth corner movement. Stop the app by focusing the preview window and pressing **`q`** (or pressing `Ctrl+C` in the terminal).

## Controls

### Right Hand — Virtual Mouse
| Gesture | Action |
| :--- | :--- |
| Index finger up (middle down) | Move cursor |
| Quick Index + Thumb pinch | Left click |
| Hold Index + Thumb pinch (`>= 0.12s`) | Drag and drop |
| Middle + Thumb pinch | Right click |
| Index + Middle up (ring & pinky down) | Scroll mode — move hand up/down from anchor |
| Open palm, all 5 fingers spread (hold `1s`) | Pause / resume mouse tracking |

### Left Hand — System Volume
| Gesture | Action |
| :--- | :--- |
| Thumb + Index pinch distance | Adjust master volume (`0–100%`) |
| Index + Middle up (ring & pinky down) | Lock / unlock volume |

### Keyboard Shortcuts
| Key | Action |
| :--- | :--- |
| `q` | Quit (releases active drag and webcam) |
| `t` | Toggle always-on-top preview window |

## Tunable Settings (`mouse.py`)

| Constant | Default | Purpose |
| :--- | :--- | :--- |
| `CAM_W`, `CAM_H` | `1280`, `720` | Webcam capture resolution |
| `MOUSE_SENSITIVITY` | `1.65` | Cursor travel speed multiplier |
| `SMOOTHING` | `2.2` | Higher = smoother cursor, lower = faster response |
| `DEADZONE` | `1.2` | Micro-jitter threshold in pixels |
| `PALM_TOGGLE_SECONDS` | `1.0` | Hold time to pause/resume tracking |

## Tech Stack

`Python` • `OpenCV` • `MediaPipe Tasks API` • `NumPy` • `PyAutoGUI` • `Pycaw`
