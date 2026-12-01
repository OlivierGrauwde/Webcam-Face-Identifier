"""Download the two model files from the OpenCV model zoo into this folder."""
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": "face_detection_yunet",
    "face_recognition_sface_2021dec.onnx": "face_recognition_sface",
}


def main():
    project_folder = Path(__file__).parent

    for filename, model_folder in MODELS.items():
        destination = project_folder / filename
        if destination.exists():
            print(f"{filename} is already there, skipping")
            continue

        print(f"Downloading {filename} ...")
        # Download to a temporary name, so an interrupted download
        # doesn't leave a broken model behind.
        partial = project_folder / (filename + ".part")
        urllib.request.urlretrieve(f"{BASE_URL}/{model_folder}/{filename}", partial)
        partial.replace(destination)

    print("Done")


if __name__ == "__main__":
    main()
