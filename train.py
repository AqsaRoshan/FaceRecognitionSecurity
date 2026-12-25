
import cv2
import os
import re
import json
import numpy as np
from collections import Counter

DATASET_FOLDER = "dataset"
TRAINER_FOLDER = "trainer"
USER_FILE = "users.json"

os.makedirs(TRAINER_FOLDER, exist_ok=True)

# Check registered users
if not os.path.exists(USER_FILE):
    print("users.json not found!")
    exit()

with open(USER_FILE, "r") as file:
    users = json.load(file)

faces = []
ids = []

# Read dataset images
if not os.path.exists(DATASET_FOLDER):
    print("Dataset folder not found!")
    exit()

for filename in os.listdir(DATASET_FOLDER):

    if not filename.lower().endswith(".jpg"):
        continue

    match = re.fullmatch(
        r"user\.(\d+)\.(\d+)\.jpg",
        filename
    )

    if not match:
        continue

    user_id = int(match.group(1))

    if str(user_id) not in users:
        print("Skipping image with unregistered ID:", filename)
        continue

    image_path = os.path.join(
        DATASET_FOLDER,
        filename
    )

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        print("Skipping unreadable image:", filename)
        continue

    # Ensure consistent image dimensions
    image = cv2.resize(
        image,
        (200, 200)
    )

    faces.append(image)
    ids.append(user_id)

# Check training data
if len(faces) == 0:
    print("No valid training images found!")
    exit()

# Create and train LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(
    faces,
    np.array(ids, dtype=np.int32)
)

# Save trained model
model_path = os.path.join(
    TRAINER_FOLDER,
    "trainer.yml"
)

recognizer.save(model_path)

# Display training report
image_counts = Counter(ids)

print("\n================================")
print("FACE TRAINING COMPLETED!")
print("================================")

print("Total training images:", len(faces))

for user_id, count in sorted(image_counts.items()):
    print(
        f"User ID {user_id} "
        f"({users[str(user_id)]}): {count} images"
    )

print("Model saved:", model_path)
print("================================")
