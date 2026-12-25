
import cv2
import os
import json
import glob

# Settings
USER_FILE = "users.json"
DATASET_FOLDER = "dataset"
MAX_IMAGES = 100

os.makedirs(DATASET_FOLDER, exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Load existing users
if os.path.exists(USER_FILE):
    with open(USER_FILE, "r") as file:
        users = json.load(file)
else:
    users = {}

# Get user details
user_id = input("Enter your registered User ID: ").strip()

if not user_id.isdigit():
    print("Invalid user ID.")
    exit()

if user_id in users:
    name = users[user_id]
    print(f"Adding more images for registered user: {name}")
else:
    name = input("Enter User Name: ").strip()

    if not name:
        print("Invalid name.")
        exit()

# Find next available image number
existing_images = glob.glob(
    os.path.join(DATASET_FOLDER, f"user.{user_id}.*.jpg")
)

image_numbers = []

for image_path in existing_images:
    try:
        number = int(
            os.path.basename(image_path).split(".")[2]
        )
        image_numbers.append(number)
    except (ValueError, IndexError):
        continue

next_number = max(image_numbers, default=0) + 1

# Open webcam
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Webcam not found!")
    exit()

count = 0
frame_count = 0

print("\nADDITIONAL FACE ENROLLMENT")
print("Look at the camera.")
print("Slowly turn left and right.")
print("Try different natural expressions.")
print("Move slightly closer and farther.")
print("Press Q to stop.")

try:
    while count < MAX_IMAGES:

        ret, frame = cam.read()

        if not ret:
            print("Unable to read webcam.")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        frame_count += 1

        # Select the largest detected face
        if len(faces) > 0:

            x, y, w, h = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Capture every 5th frame
            if frame_count % 5 == 0:

                face_img = gray[y:y+h, x:x+w]

                face_img = cv2.resize(
                    face_img,
                    (200, 200)
                )

                filename = (
                    f"{DATASET_FOLDER}/"
                    f"user.{user_id}.{next_number + count}.jpg"
                )

                saved = cv2.imwrite(
                    filename,
                    face_img
                )

                if saved:
                    count += 1

            cv2.putText(
                frame,
                f"New Images: {count}/{MAX_IMAGES}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        else:
            cv2.putText(
                frame,
                "Position your face in the camera",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Additional Face Enrollment",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cam.release()
    cv2.destroyAllWindows()

# Save user details
if count > 0:

    users[user_id] = name

    with open(USER_FILE, "w") as file:
        json.dump(users, file, indent=4)

    print("\nADDITIONAL ENROLLMENT COMPLETED!")
    print("User:", name)
    print("New images captured:", count)
    print("Previous images preserved.")

else:
    print("\nNo additional images captured.")
