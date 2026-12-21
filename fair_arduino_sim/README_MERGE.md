# fAIr simulator + Arduino decision (folder `fair_arduino_sim/`)

This folder is a **copy** of the simulator (`robot_simulation.py`, `arena_3d.py`, `robot_face.py`,
`voice_input.py`, `gesture_input.py`) in which the movement decision comes from the Arduino.
The original files in the repo root are not touched: run the old simulator from the root, the new one from here.

```
webcam -> MediaPipe (laptop) -> 21 hand points -> 40 int8 numbers (training/features.py)
      -> USB serial -> Arduino Uno: model + safety rules -> decision -> back to the laptop
      -> Pygame simulator drives the robot with that decision
```

| File | Role |
|---|---|
| `arduino_link.py` | serial link to the Uno (same protocol as `bridge/gesture_bridge.py`) and `EmulatedLink`, the Python twin with the same safety rules, for tests without a board |
| `arduino_gesture_input.py` | `ArduinoGestureCamera`: same interface as the old `GestureCamera`, but each frame is sent to the board and the board's answer becomes the simulator's `Decision` |
| `robot_simulation.py` | the old simulator with small edits (search for `Arduino`/`LINK`): camera class swapped, `--port` / `--emulate`, board info in the panel and in the log |
| `gesture_input.py` | the old file; only change: it also finds `gesture_recognizer.task` in the repo root |
| `analyze_sim_log.py` | latency and command figures from `gesture_events_arduino.jsonl` |

## Run (from the repo root, virtual environment active)
```powershell
.\.venv\Scripts\python.exe -m pip install -r fair_arduino_sim\requirements-sim.txt
# without the board (Python twin of the model):
.\.venv\Scripts\python.exe fair_arduino_sim\robot_simulation.py --emulate reports\model_int8.npz
# with the board (close the Arduino Serial Monitor first):
.\.venv\Scripts\python.exe fair_arduino_sim\robot_simulation.py --port COM8
```
Everything else works as in the old README: `C` switches to a phone stream, `--camera 1`, `--versus`, `--3d`, `--keyboard` (keyboard only, no Arduino needed), `--voice`.

## What is decided where
- **Arduino:** class, confidence, the hold-3-frames rule, STOP for AUTRE / low confidence, the 350 ms link watchdog. The robot in the simulator applies exactly the command the board answers.
- **Laptop:** hand points, no-hand stop, "no answer from the board in 150 ms" stop, video-feed timeout (the old 350 ms rule), the closed fist that fires in 1v1 (the model has no fist class; Google's label is still used for that one thing).
- Log: `gesture_events_arduino.jsonl` has the old fields plus `decision_source`, `board_inference_us`, `serial_rtt_ms`, `board_model_id`.

## Test without a camera, board or screen
`python tests/test_sim_merge.py` (needs pygame, mediapipe, g++).
