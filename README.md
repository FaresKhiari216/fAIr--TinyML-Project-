# fAIr robot simulator

The Pygame simulation is the S4 milestone in the fAIr project brief. MediaPipe classifies gestures locally from the PC webcam or a phone stream and sends the resulting command to the simulated drive. The robot can move around a 2D obstacle course, with a simulated forward distance sensor.

## Drive with the PC camera or phone

With Python 3.11 installed, run these commands in PowerShell from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gestures.txt
curl.exe --fail --location --output gesture_recognizer.task https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
.\.venv\Scripts\python.exe robot_simulation.py
```

The simulator opens the PC webcam by default. Click **Use phone** or press **C** to switch. The first time, paste your phone's video URL and click **Connect**. The simulator remembers it until you quit. Click **Use PC** or press **C** again to switch back.

To use the phone, connect it and the computer to the same local network and start the phone's MJPEG/HTTP or RTSP stream. You can also start directly on the phone by passing its video endpoint on the command line.

```powershell
.\.venv\Scripts\python.exe robot_simulation.py --stream 'http://192.168.1.20:8080/video'
```

The preview shows the classified gesture command, confidence and latency. The larger command above them shows what the simulated drive actually applies. Show one hand and hold a movement sign. Motion requires a confidence score above 0.65 and a consistent sign for at least 150 ms. An open palm stops immediately. An unclear or absent hand, a disconnected stream, or a frame or decision that is 350 ms old stops the drive automatically. The video input retries a disconnected phone stream.

| Hand sign | Robot command |
| --- | --- |
| Thumb up | `AVANCER` |
| Thumb down | `RECULER` |
| Peace sign | `GAUCHE` |
| Index finger pointing up | `DROITE` |
| Open palm | `STOP` |
| Other gesture, low confidence, or no hand | `AUTRE` (applies `STOP`) |

Press **B** to simulate the robot's physical button. The LED flashes and a short beep plays if audio is available. Movement keys work in keyboard mode and can override gestures when the PC webcam is active. Add `--camera 1` to select a second PC webcam. Phone-stream mode takes its drive commands exclusively from the gesture pipeline.

## Check the gesture log

Gesture modes append events to `gesture_events.jsonl`. Use `--log test-run.jsonl` for a separate run. The log records the predicted class, confidence, applied command, automatic stop reason, inference time, and elapsed time from receiving the decoded frame to applying its command in Pygame. It contains no video frames. Phone capture, network transit, and motor response are outside that latency measurement. The project targets of ≥90% test accuracy and ≤350 ms image-to-command latency still need validation on the Raspberry Pi 4 and the team's test videos.

## Drive with the keyboard

With Python 3.11 installed, open PowerShell in this directory and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe robot_simulation.py --keyboard
```

| Action | Keys |
| --- | --- |
| Drive forward or reverse | Up / Down or W / S |
| Turn left or right | Left / Right or A / D |
| Trigger the LED and speaker | B |
| Reset to the starting pose | R |
| Quit | Esc |

Hold a drive key and a turn key together to steer while moving.

## Play a local 1v1

Press **V** in the simulator to start a match, or launch with `--versus`. Add `--keyboard` if both players want to use the same keyboard without a camera. Each hit earns one point. Obstacles block pulses, and both robots return to their starting positions after a hit. The first to five points wins.

| Player | Drive | Fire |
| --- | --- | --- |
| 1 (mint) | Usual hand signs or WASD | Hold a closed fist briefly, or press Space |
| 2 (orange) | Arrow keys | Enter |

Each closed fist fires one pulse. Open your hand briefly before making another fist. Press **R** for a rematch or **V** to return to solo mode.

## See how the robot works

The cutaway below the course shows how the Raspberry Pi sends drive commands to the motor driver. The two motor indicators and animated wheel treads show each side's direction. Drive forward or reverse to see both wheels move together, then turn in place to see them spin in opposite directions. The front sensor shows the same distance as the beam in the course. Press **B** to see the LED flash and the speaker indicate when it beeps.

Both robots have a pixel face display. It shows when a robot is driving, turning, reversing, or blocked. In 1v1 it reacts to firing, taking a hit, and the match result. The cutaway shows a larger copy of Player 1's display.

## View the arena in 3D

Press **Tab** to switch between the top-down and 3D views during play. In 3D, hold **Q** or **E** to orbit the arena. The current robot positions, scores, and camera input carry over between views.

```powershell
.\.venv\Scripts\python.exe robot_simulation.py --3d --versus
```

## Drive with voice commands

Install the voice dependencies and unpack the English [Vosk model](https://alphacephei.com/vosk/models.html) in the project directory once.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
curl.exe --fail --location --output vosk-model-small-en-us-0.15.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
Expand-Archive -Path vosk-model-small-en-us-0.15.zip -DestinationPath .
```

Run with **`--voice`** for 2D or **`--3d --voice`** for 3D. Add `--keyboard` to use voice without a camera, or `--versus` to give P1 voice control in a match.

```powershell
.\.venv\Scripts\python.exe robot_simulation.py --3d --voice
```

Say **forward**, **backward**, **left**, **right**, or **stop**, one word at a time with a short pause. A direction command moves or turns the robot briefly. Keyboard movement and a recognized open palm take precedence over spoken directions. The microphone input runs locally and the simulator does not save recordings.
