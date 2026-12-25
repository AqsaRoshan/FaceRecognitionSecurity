
from flask import (
    Flask, render_template, Response, make_response,
    request, redirect, url_for, flash
)

from camera import FaceCamera

import sqlite3
import json
import csv
import io
import cv2
import os
import sys
import glob
import time
import shutil
import subprocess
import threading


app = Flask(__name__)
app.secret_key = "local-face-security-demo-key"

camera = FaceCamera()
admin_lock = threading.Lock()

USER_FILE = "users.json"
DATASET_FOLDER = "dataset"
GALLERY_SCRIPT = "build_sface_gallery.py"
MAX_IMAGES = 100


# -------------------------------
# DATABASE AND DASHBOARD FUNCTIONS
# -------------------------------

def get_logs():
    conn = sqlite3.connect("security.db")
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM access_logs ORDER BY id DESC"
    )

    logs = cursor.fetchall()
    conn.close()

    return logs


def get_users():
    if not os.path.exists(USER_FILE):
        return []

    with open(USER_FILE, "r") as file:
        users = json.load(file)

    return [
        {"id": user_id, "name": name}
        for user_id, name in users.items()
    ]


def load_users():
    if not os.path.exists(USER_FILE):
        return {}

    with open(USER_FILE, "r") as file:
        return json.load(file)


def save_users(users):
    with open(USER_FILE, "w") as file:
        json.dump(users, file, indent=4)


def get_alerts():
    conn = sqlite3.connect("security.db")
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM security_alerts ORDER BY id DESC"
    )

    alerts = cursor.fetchall()
    conn.close()

    return alerts


def get_analytics():
    conn = sqlite3.connect("security.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            SUM(CASE WHEN status = 'Granted' THEN 1 ELSE 0 END),
            SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END)
        FROM access_logs
    """)

    result = cursor.fetchone()

    granted_total = result[0] or 0
    denied_total = result[1] or 0

    cursor.execute("""
        SELECT
            DATE(timestamp) AS day,
            SUM(CASE WHEN status = 'Granted' THEN 1 ELSE 0 END),
            SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END)
        FROM access_logs
        WHERE DATE(timestamp) >= DATE('now', '-6 days')
        GROUP BY DATE(timestamp)
        ORDER BY day
    """)

    daily_results = cursor.fetchall()
    conn.close()

    daily_data = {
        row[0]: {
            "granted": row[1] or 0,
            "denied": row[2] or 0
        }
        for row in daily_results
    }

    from datetime import date, timedelta

    chart_labels = []
    granted_data = []
    denied_data = []

    today = date.today()

    for i in range(6, -1, -1):
        current_day = today - timedelta(days=i)
        day_key = current_day.isoformat()

        chart_labels.append(current_day.strftime("%d %b"))

        values = daily_data.get(
            day_key,
            {"granted": 0, "denied": 0}
        )

        granted_data.append(values["granted"])
        denied_data.append(values["denied"])

    return {
        "granted_total": granted_total,
        "denied_total": denied_total,
        "chart_labels": chart_labels,
        "granted_data": granted_data,
        "denied_data": denied_data
    }


# -------------------------------
# FACE GALLERY MANAGEMENT
# -------------------------------

def rebuild_gallery():
    result = subprocess.run(
        [sys.executable, GALLERY_SCRIPT],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr or result.stdout or
            "SFace gallery creation failed."
        )

    if not os.path.exists("sface_gallery.npz"):
        raise RuntimeError(
            "SFace gallery file was not created."
        )

    return result.stdout


def capture_new_user(user_id):
    """
    Capture face images using the local webcam.
    The main dashboard camera must be stopped first.
    """

    os.makedirs(DATASET_FOLDER, exist_ok=True)

    existing_images = glob.glob(
        os.path.join(
            DATASET_FOLDER,
            f"user.{user_id}.*.jpg"
        )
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

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        raise RuntimeError("Unable to open webcam.")

    count = 0
    frame_count = 0
    saved_files = []

    print("\nNEW USER ENROLLMENT")
    print("Look at the camera.")
    print("Slowly turn your face left and right.")
    print("Try different natural expressions.")
    print("Press Q to finish early.")

    try:
        while count < MAX_IMAGES:

            ret, frame = webcam.read()

            if not ret:
                raise RuntimeError(
                    "Unable to read from webcam."
                )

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

            if len(faces) > 0:

                x, y, w, h = max(
                    faces,
                    key=lambda face: face[2] * face[3]
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                if frame_count % 5 == 0:

                    face_image = gray[y:y+h, x:x+w]

                    face_image = cv2.resize(
                        face_image,
                        (200, 200)
                    )

                    filename = os.path.join(
                        DATASET_FOLDER,
                        f"user.{user_id}.{next_number + count}.jpg"
                    )

                    if cv2.imwrite(filename, face_image):
                        saved_files.append(filename)
                        count += 1

                message = f"Images captured: {count}/{MAX_IMAGES}"

            else:
                message = "Position your face in the camera"

            cv2.putText(
                frame,
                message,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press Q to finish",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Admin - New User Enrollment",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        webcam.release()
        cv2.destroyAllWindows()

    if count == 0:
        for filename in saved_files:
            if os.path.exists(filename):
                os.remove(filename)

        raise RuntimeError(
            "No face images were captured."
        )

    return count, saved_files


def restart_camera():
    global camera
    camera = FaceCamera()


# -------------------------------
# LIVE VIDEO
# -------------------------------

def generate_frames():
    last_camera = None
    last_frame_id = None

    while True:
        current_camera = camera

        if current_camera is not last_camera:
            last_camera = current_camera
            last_frame_id = None

        frame, frame_id = current_camera.get_next_frame(
            last_frame_id=last_frame_id,
            timeout=0.5
        )

        if frame is None:
            if not current_camera.running:
                time.sleep(0.05)
            continue

        last_frame_id = frame_id

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame
            + b"\r\n"
        )


# -------------------------------
# MAIN DASHBOARD
# -------------------------------

@app.route("/")
def dashboard():

    logs = get_logs()
    users = get_users()
    alerts = get_alerts()
    analytics = get_analytics()

    total = len(logs)

    granted = sum(
        1 for log in logs
        if log["status"] == "Granted"
    )

    denied = sum(
        1 for log in logs
        if log["status"] == "Denied"
    )

    return render_template(
        "index.html",
        logs=logs,
        users=users,
        alerts=alerts,
        total=total,
        granted=granted,
        denied=denied,
        analytics=analytics
    )


# -------------------------------
# ADMIN: REGISTER NEW USER
# -------------------------------

@app.route("/admin/enroll", methods=["POST"])
def admin_enroll():

    global camera

    user_id = request.form.get(
        "user_id", ""
    ).strip()

    name = request.form.get(
        "name", ""
    ).strip()

    if not user_id.isdigit() or not name:
        flash(
            "Enter a valid numeric User ID and name.",
            "error"
        )
        return redirect(url_for("dashboard"))

    if len(name) > 60 or len(user_id) > 12:
        flash(
            "The name or User ID is too long.",
            "error"
        )
        return redirect(url_for("dashboard"))

    with admin_lock:

        users = load_users()

        if user_id in users:
            flash(
                "This User ID is already registered.",
                "error"
            )
            return redirect(url_for("dashboard"))

        saved_files = []
        user_added = False

        camera.stop()

        try:
            print("\nStarting admin enrollment...")

            count, saved_files = capture_new_user(user_id)

            users[user_id] = name
            save_users(users)
            user_added = True

            output = rebuild_gallery()
            print(output)

            flash(
                f"{name} registered successfully using {count} images.",
                "success"
            )

        except Exception as error:

            print("Enrollment error:", error)

            if user_added:
                users.pop(user_id, None)
                save_users(users)

            for filename in saved_files:
                if os.path.exists(filename):
                    os.remove(filename)

            flash(
                f"Enrollment failed: {error}",
                "error"
            )

        finally:
            restart_camera()

    return redirect(url_for("dashboard"))


# -------------------------------
# ADMIN: REMOVE REGISTERED USER
# -------------------------------

@app.route(
    "/admin/delete/<user_id>",
    methods=["POST"]
)
def admin_delete(user_id):

    global camera

    with admin_lock:

        users = load_users()

        if user_id not in users:
            flash(
                "User was not found.",
                "error"
            )
            return redirect(url_for("dashboard"))

        if len(users) <= 1:
            flash(
                "At least one registered user must remain.",
                "error"
            )
            return redirect(url_for("dashboard"))

        old_users = users.copy()

        trash_folder = os.path.join(
            DATASET_FOLDER,
            f".admin_trash_{user_id}"
        )

        moved_files = []

        camera.stop()

        try:
            os.makedirs(trash_folder, exist_ok=True)

            matching_files = glob.glob(
                os.path.join(
                    DATASET_FOLDER,
                    f"user.{user_id}.*.jpg"
                )
            )

            for file_path in matching_files:

                destination = os.path.join(
                    trash_folder,
                    os.path.basename(file_path)
                )

                shutil.move(file_path, destination)
                moved_files.append(destination)

            removed_name = users.pop(user_id)
            save_users(users)

            output = rebuild_gallery()
            print(output)

            shutil.rmtree(
                trash_folder,
                ignore_errors=True
            )

            flash(
                f"{removed_name} and their face images were removed.",
                "success"
            )

        except Exception as error:

            print("Deletion error:", error)

            save_users(old_users)

            for moved_file in moved_files:
                if os.path.exists(moved_file):
                    shutil.move(
                        moved_file,
                        os.path.join(
                            DATASET_FOLDER,
                            os.path.basename(moved_file)
                        )
                    )

            shutil.rmtree(
                trash_folder,
                ignore_errors=True
            )

            flash(
                f"Could not remove user: {error}",
                "error"
            )

        finally:
            restart_camera()

    return redirect(url_for("dashboard"))


# -------------------------------
# VIDEO FEED
# -------------------------------

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# -------------------------------
# EXPORT ACCESS LOGS
# -------------------------------

@app.route("/export_logs")
def export_logs():

    logs = get_logs()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Person Name",
        "Status",
        "Confidence",
        "Timestamp"
    ])

    for log in logs:

        writer.writerow([
            log["id"],
            log["person_name"],
            log["status"],
            log["confidence"],
            log["timestamp"]
        ])

    response = make_response(
        "\ufeff" + output.getvalue()
    )

    response.headers["Content-Disposition"] = (
        "attachment; filename=access_logs.csv"
    )

    response.headers["Content-Type"] = (
        "text/csv; charset=utf-8"
    )

    return response


# -------------------------------
# RUN APPLICATION
# -------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False,
        threaded=True,
        port=5000
    )
