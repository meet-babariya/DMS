# Driver Drowsiness Detection System

This is a comprehensive Driver Drowsiness Detection System built as specified in the SSoT.

## Project Structure
- `step1_extract_and_autolabel.py`: Unzips images/videos and auto-labels via EAR.
- `step2_train.py`: Trains a MobileNetV2 on the dataset using PyTorch.
- `step3_evaluate.py`: Evaluates the model and generates a confusion matrix.
- `step4_inference_server.py`: Flask + WebSocket backend for live inference.
- `step5_alert.py`: Alarm sound module using PyGame.
- `frontend/index.html`: Web interface for interacting with the live inference server.

## Installation
```
pip install -r requirements.txt
```

Run steps 1 through 4 sequentially. Open `frontend/index.html` for testing.
