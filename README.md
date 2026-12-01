# Webcam Face Identification

Live face identification from a webcam, written in Python with OpenCV. Enroll a face with one key press, and the app labels that person whenever it sees them again. Everything runs locally on your computer.

## How it works

1. **YuNet** finds the faces in each video frame.
2. Each face is cut out and straightened, so the recognition model only sees the face.
3. **SFace** turns the face into 128 numbers (an *embedding*).
4. The embedding is compared with the saved ones using cosine similarity. A score of 0.363 or higher counts as a match.

Known faces get a green box with a name and score, such as `Person 1 (0.71)`. Other faces get a red box labelled `unknown`.

## Requirements

- Python 3 (tested with 3.13 on Windows)
- A webcam

## Setup

Clone or download this repository, then open a terminal in its folder.

**Windows (PowerShell)**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_models.py
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
```

## Usage

```bash
python main.py
```

Click the video window first, then use these keys:

| Key | Action |
|-----|--------|
| `e` | Enroll the biggest face on screen. If it is already recognized, add another sample to that person. |
| `c` | Clear the database |
| `q` | Quit |

A person can have up to 10 samples. Adding a few while turning your head or changing the lighting can make recognition more reliable.

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--camera` | `0` | Webcam number |
| `--threshold` | `0.363` | Minimum similarity for a match. Raise it if people get mixed up, lower it if someone isn't recognized. |
| `--det-score` | `0.8` | Minimum confidence for detecting a face |
| `--db` | `faces.json` | File where known faces are saved |
| `--auto` | off | Enroll unknown faces automatically (can create duplicates) |
| `--auto-frames` | `15` | Frames a face must stay unknown before auto-enrolling |
| `--detector` | YuNet file name | Path to the detection model |
| `--recognizer` | SFace file name | Path to the recognition model |

## Troubleshooting

- **`No module named 'cv2'`**: activate the virtual environment, then install the requirements again.
- **`Can't read ONNX file`**: check that the model file exists. The SFace model is about 37 MB. If yours is much smaller, delete it and run `python download_models.py` again.
- **`Targets are not supported by the new graph engine`**: this warning from OpenCV 5 is harmless.
- **`Could not open the camera`**: close other apps that use the webcam, or try `--camera 1`.

## Privacy

Face embeddings are biometric data. They are stored only in `faces.json` on your computer, and that file is excluded from Git. Ask for permission before enrolling anyone, and check the laws that apply to you.

This is a hobby project. It does not detect spoofing (a photo of a person can be recognized as that person), so don't use it for security or access control.

## Credits

The models come from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) and have their own licenses:

- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (face detection)
- [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (face recognition)
