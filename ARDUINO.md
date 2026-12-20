# fAIr - gesture model on the Arduino Uno R3

```
webcam (laptop) -> MediaPipe: 21 hand landmarks -> 40 int8 features -+
                                                                      | USB serial, 115200 baud
Arduino Uno R3: tiny MLP (40 -> 16 -> 6, int8) -> safety rules -> decision back to the laptop  <-+
```

MediaPipe stays on the laptop (it is far too big for 2 KB of RAM). What runs **on the Arduino** is the
classifier that turns the hand shape into one of 6 commands, plus all the safety logic
(confidence threshold, 3-frame hold, 350 ms link watchdog).

**Hardware for now: only the Arduino Uno R3 and its USB cable.** No external LEDs, motors or wheels yet.
The robot, the course and the reverse/obstacle indications stay in the Pygame simulator on the laptop;
the Arduino only runs the model and sends its decision back. External parts are added later (see the last section).

## Folder content (copy into the root of the repo)
| Path | Role |
|---|---|
| `training/hagrid_to_landmarks.py` | HaGRID images -> `data/hagrid_landmarks.csv` (MediaPipe + class mapping) |
| `training/collect_landmarks.py` | optional: record labelled samples from the webcam -> `data/landmarks.csv` |
| `training/train_export.py` | train, quantise to int8, write `firmware/.../model.h` + `reports/model_report.json` |
| `training/features.py`, `int8_mlp_ref.py` | shared preprocessing / bit-exact Python twin of the Arduino maths |
| `firmware/gesture_classifier/` | the sketch (open the `.ino` in the Arduino IDE) |
| `bridge/gesture_bridge.py` | laptop -> Arduino link, logs every frame |
| `bridge/analyze_log.py` | latency / on-board inference figures for the cahier |
| `tests/` | `test_pipeline.py`, `test_bridge.py` (need g++) and `test_hagrid.py` |

`model.h` shipped here is a **DEMO** trained on synthetic data: it only lets you test the board.

## 0. Setup (once)
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-arduino.txt
```
`gesture_recognizer.task` must be in the repo root (see README.md).

## 1. Test the board with the demo model
1. Arduino IDE 2.x -> open `firmware/gesture_classifier/gesture_classifier.ino`.
2. Tools > Board > Arduino AVR Boards > **Arduino Uno**; Tools > Port > the Arduino's port.
3. Upload. Note the "Sketch uses ... / Global variables use ..." lines: they are your flash and RAM figures.
4. Tools > Serial Monitor, **115200 baud**. You should see `BOOT,<model id>`.
5. Type `T` and Enter: 6 lines + `T,OK`. The last column is the inference time on the board in microseconds.
6. Close the Serial Monitor before using the bridge (only one program can hold the port).

## 2. Get the training data from HaGRID (no recording)
```powershell
pip install -U huggingface_hub
hf download cj-mills/hagrid-sample-30k-384p --repo-type dataset --local-dir data/hagrid
.\.venv\Scripts\python.exe training\hagrid_to_landmarks.py --root data\hagrid --annotations data\hagrid
```
MediaPipe (Google's model) finds the hand in every image, `features.py` makes the 40 numbers, the HaGRID class gives the label.
Mapping (edit the constants at the top of `training/hagrid_to_landmarks.py` if you disagree):
like -> AVANCER, dislike -> RECULER, peace -> GAUCHE, one -> DROITE, palm + stop -> STOP,
fist/ok/call/rock/mute/four/three/no_gesture -> AUTRE. Left out: two_up, two_up_inverted, peace_inverted, stop_inverted, three2.
`--per-class 100` for a quick test, `--require-agree` to keep only images where Google's own gesture label agrees.
Output: `data/hagrid_landmarks.csv` (+ `.report.json`). Cite HaGRID (Kapitanov et al., WACV 2024) and check its licence.

Optional, 5 minutes: record your own hands to measure the HaGRID-to-webcam gap:
```powershell
.\.venv\Scripts\python.exe training\collect_landmarks.py --session team_check
```
Keys 1-6 = AVANCER, RECULER, GAUCHE, DROITE, STOP, AUTRE (same key again = stop).

## 3. Train and export
```powershell
.\.venv\Scripts\python.exe training\train_export.py --csv data\hagrid_landmarks.csv
```
With many subjects, 20 % of the persons are kept out for the test. Own-webcam test:
`--csv data\hagrid_landmarks.csv data\landmarks.csv --test-sessions team_check`.
Read `reports/model_report.json`: accuracy float32 vs int8, confusion matrix, bytes of flash.

## 4. Flash the real model, run it
Re-upload the sketch (it now contains the new `model.h`), type `T` again: it must print `T,OK`.
```powershell
.\.venv\Scripts\python.exe bridge\gesture_bridge.py --port COM5
.\.venv\Scripts\python.exe bridge\analyze_log.py bridge_log.jsonl
```
No board yet? `--emulate reports\model_int8.npz` runs the exact same model in Python.

## Serial protocol
Laptop -> Arduino: `0xA5, seq, 40 x int8, checksum` (checksum = (seq + sum of features) & 0xFF).
Arduino -> laptop: `P,seq,class,confidence %,inference us,applied command`. Classes: 0 AVANCER 1 RECULER 2 GAUCHE 3 DROITE 4 STOP 5 AUTRE.

## What you see on the board (no wiring)
The Uno has four small LEDs of its own, near the USB socket:
- **ON** (green): power is on.
- **L** (orange, pin 13): lit while a move command is applied; off for STOP/AUTRE, on link loss and at start-up.
- **TX** (yellow): flickers when the Arduino sends data to the laptop.
- **RX** (yellow): flickers when the laptop sends data (bridge frames, the letter `T`).

The exact command is always shown in the bridge window and in the Serial Monitor.
Pins D4-D9 do nothing while nothing is connected to them.

## Later, when you get the parts
- Reverse LED: D8 -> 220 ohm -> LED anode (long leg); cathode -> GND.
- Front/obstacle LED: D9 -> 220 ohm -> LED anode; cathode -> GND (reserved).
- Motors: set `USE_MOTORS 1` in the sketch; L298N IN1/IN2 = D4/D5 (left), IN3/IN4 = D6/D7 (right). Motors need their own battery, never the 5 V pin.
