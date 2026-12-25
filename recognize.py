
import cv2
import json
import time
from database import initialize_database, log_access

initialize_database()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

with open("users.json", "r") as file:
    users = json.load(file)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Webcam not found!")
    exit()

last_logged = {}
print("Face Recognition Security System Started!")
print("Press Q to exit.")

while True:
    ret, frame = cam.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        user_id, confidence = recognizer.predict(face_img)

        if confidence < 70 and str(user_id) in users:
            name = users[str(user_id)]
            status = "Granted"
            label = "ACCESS GRANTED: " + name
            color = (0, 255, 0)
            log_key = str(user_id)
        else:
            name = "Unknown Person"
            status = "Denied"
            label = "UNKNOWN PERSON"
            color = (0, 0, 255)
            log_key = "unknown"

        # Save one record per person every 30 seconds
        current_time = time.time()

        if current_time - last_logged.get(log_key, 0) >= 30:
            log_access(name, status, float(confidence))
            last_logged[log_key] = current_time
            print("Log saved:", name, "-", status)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.putText(
            frame, label, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    cv2.imshow("AI Face Recognition Security System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
