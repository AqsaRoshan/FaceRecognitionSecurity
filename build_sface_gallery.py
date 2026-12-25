
import cv2
import numpy as np
import json
import os
import glob

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
DATASET_FOLDER = "dataset"
OUTPUT_FILE = "sface_gallery.npz"


def main():
    print("Starting SFace gallery creation...")

    # Check model files
    if not os.path.exists(YUNET_MODEL):
        print("ERROR: YuNet model file not found.")
        return

    if not os.path.exists(SFACE_MODEL):
        print("ERROR: SFace model file not found.")
        return

    if not os.path.exists(DATASET_FOLDER):
        print("ERROR: Dataset folder not found.")
        return

    # Load registered users
    with open("users.json", "r") as file:
        users = json.load(file)

    # Load YuNet face detector and SFace recognizer
    detector = cv2.FaceDetectorYN_create(
        YUNET_MODEL, "", (320, 320), 0.8, 0.3, 5000
    )

    recognizer = cv2.FaceRecognizerSF_create(
        SFACE_MODEL, ""
    )

    embeddings_by_user = {}
    processed = 0
    skipped = 0

    image_paths = glob.glob(
        os.path.join(DATASET_FOLDER, "*.jpg")
    )

    print("Images found:", len(image_paths))

    for image_path in image_paths:
        filename = os.path.basename(image_path)
        parts = filename.split(".")

        # Expected filename: user.ID.COUNT.jpg
        if len(parts) < 4 or parts[0] != "user":
            skipped += 1
            continue

        user_id = parts[1]

        if user_id not in users:
            skipped += 1
            continue

        image = cv2.imread(image_path)

        if image is None:
            skipped += 1
            continue

        # Detect face
        height, width = image.shape[:2]
        detector.setInputSize((width, height))

        _, faces = detector.detect(image)

        if faces is None or len(faces) == 0:
            skipped += 1
            continue

        # Use the largest detected face
        faces = sorted(
            faces,
            key=lambda face: face[2] * face[3],
            reverse=True
        )

        face = faces[0]

        # Align face and extract SFace features
        aligned_face = recognizer.alignCrop(image, face)
        embedding = recognizer.feature(aligned_face)

        embedding = embedding.flatten().astype(np.float32)

        embeddings_by_user.setdefault(user_id, []).append(embedding)

        processed += 1

    if not embeddings_by_user:
        print("\nNo usable face images were found.")
        print("We may need to capture fresh enrollment images.")
        return

    # Create one average embedding for each registered user
    gallery_ids = []
    gallery_names = []
    gallery_embeddings = []

    for user_id, embeddings in embeddings_by_user.items():
        average_embedding = np.mean(
            np.array(embeddings), axis=0
        )

        norm = np.linalg.norm(average_embedding)

        if norm > 0:
            average_embedding = average_embedding / norm

        gallery_ids.append(user_id)
        gallery_names.append(users[user_id])
        gallery_embeddings.append(average_embedding)

        print(
            f"Created profile for {users[user_id]} "
            f"using {len(embeddings)} images."
        )

    # Save the SFace gallery
    np.savez(
        OUTPUT_FILE,
        ids=np.array(gallery_ids),
        names=np.array(gallery_names),
        embeddings=np.array(gallery_embeddings)
    )

    print("\n========== GALLERY REPORT ==========")
    print("Images processed:", processed)
    print("Images skipped:", skipped)
    print("Registered users:", len(gallery_ids))
    print("Saved file:", OUTPUT_FILE)
    print("====================================")


if __name__ == "__main__":
    main()
