"""Live face identification with a webcam.

YuNet finds the faces in each frame, and SFace turns each face into 128 numbers
(an "embedding"). We compare those numbers with the people stored in faces.json.

Keys:
    e  enroll the biggest face on screen
    c  clear the database
    q  quit

Models (from the opencv_zoo repo, they must be these exact versions):
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
"""
import argparse
import json
import os

import cv2
import numpy as np

MAX_SAMPLES_PER_PERSON = 10
GREEN = (0, 200, 0)
RED = (0, 0, 255)
WINDOW_TITLE = "face id  (e = enroll, c = clear, q = quit)"


# ---------------------------------------------------------------- database ---

def load_database(path):
    """Return {name: [embedding, ...]} from the JSON file, or {} if it doesn't exist."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_database(path, database):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(database, file, indent=2)


def add_sample(database, embedding, name=None):
    """Store an embedding under `name`, or under a new "Person N" if no name is given.

    Each person keeps at most MAX_SAMPLES_PER_PERSON samples. Returns the name used.
    """
    if name is None:
        name = f"Person {len(database) + 1}"
    samples = database.setdefault(name, [])
    if len(samples) < MAX_SAMPLES_PER_PERSON:
        samples.append(embedding.flatten().tolist())
    return name


# ------------------------------------------------------------- recognition ---

def get_embedding(recognizer, frame, face):
    """Cut out and straighten the face, then let SFace turn it into 128 numbers."""
    face_crop = recognizer.alignCrop(frame, face)
    return recognizer.feature(face_crop)


def find_best_match(recognizer, embedding, database):
    """Compare an embedding with every stored sample.

    Returns (name, score) of the most similar sample, or (None, -1) if the
    database is empty. A higher score means a more similar face.
    """
    best_name, best_score = None, -1.0
    for name, samples in database.items():
        for sample in samples:
            stored = np.array(sample, dtype=np.float32).reshape(1, -1)
            score = recognizer.match(embedding, stored, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_name, best_score = name, score
    return best_name, best_score


# ----------------------------------------------------------------- drawing ---

def draw_face(frame, box, label, color):
    x, y, width, height = box
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
    cv2.putText(frame, label, (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# -------------------------------------------------------------------- main ---

def parse_arguments():
    parser = argparse.ArgumentParser(description="Live face identification")
    parser.add_argument("--detector", default="face_detection_yunet_2023mar.onnx")
    parser.add_argument("--recognizer", default="face_recognition_sface_2021dec.onnx")
    parser.add_argument("--db", default="faces.json", help="where known faces are saved")
    parser.add_argument("--camera", type=int, default=0, help="webcam number")
    parser.add_argument("--threshold", type=float, default=0.363,
                        help="minimum cosine similarity to count as the same person")
    parser.add_argument("--det-score", type=float, default=0.8,
                        help="minimum confidence for the detector to report a face")
    parser.add_argument("--auto", action="store_true",
                        help="automatically enroll faces that stay unknown")
    parser.add_argument("--auto-frames", type=int, default=15,
                        help="how many frames a face must stay unknown before auto-enrolling")
    return parser.parse_args()


def open_camera(index):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise SystemExit("Could not open the camera")
    return camera


def main():
    args = parse_arguments()

    camera = open_camera(args.camera)
    ok, frame = camera.read()
    if not ok:
        raise SystemExit("Could not read from the camera")
    height, width = frame.shape[:2]

    # Arguments: model, config, input size, score threshold, NMS threshold, top-k
    detector = cv2.FaceDetectorYN.create(args.detector, "", (width, height),
                                         args.det_score, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(args.recognizer, "")
    database = load_database(args.db)

    frames_unknown = 0  # how long the biggest face has been unknown (for --auto)

    while True:
        ok, frame = camera.read()
        if not ok:
            break

        detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = detector.detect(frame)
        if faces is None:
            faces = []

        # Remember the biggest face, because that is the one we enroll.
        biggest = None  # (area, embedding, matched_name)

        for face in faces:
            x, y, face_width, face_height = face[:4].astype(int)
            embedding = get_embedding(recognizer, frame, face)

            name, score = find_best_match(recognizer, embedding, database)
            is_known = name is not None and score >= args.threshold

            if is_known:
                draw_face(frame, (x, y, face_width, face_height), f"{name} ({score:.2f})", GREEN)
            else:
                draw_face(frame, (x, y, face_width, face_height), "unknown", RED)

            area = face_width * face_height
            if biggest is None or area > biggest[0]:
                biggest = (area, embedding, name if is_known else None)

        # --auto: enroll the biggest face once it has stayed unknown long enough.
        biggest_is_unknown = biggest is not None and biggest[2] is None
        if args.auto and biggest_is_unknown:
            frames_unknown += 1
            if frames_unknown >= args.auto_frames:
                name = add_sample(database, biggest[1])
                save_database(args.db, database)
                print(f"Enrolled {name}")
                frames_unknown = 0
        else:
            frames_unknown = 0

        cv2.imshow(WINDOW_TITLE, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("e") and biggest is not None:
            # If we already know this person, add another sample to them
            # instead of creating a duplicate.
            _, embedding, known_name = biggest
            name = add_sample(database, embedding, known_name)
            save_database(args.db, database)
            print(f"Enrolled {name}")

        if key == ord("c"):
            database = {}
            save_database(args.db, database)
            print("Database cleared")

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
