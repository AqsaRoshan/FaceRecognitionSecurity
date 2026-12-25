import cv2
import numpy as np
import queue
import time
import threading

from database import initialize_database, log_access


# SFace cosine similarity threshold (higher = closer match).
RECOGNITION_THRESHOLD = 0.40

# Require repeated consecutive matches before granting access.
REQUIRED_MATCH_FRAMES = 3

# Detection and streaming optimization settings.
DETECT_MAX_WIDTH = 480
JPEG_QUALITY = 85
VERIFIED_RECHECK_INTERVAL = 3

# Per-face tracking and blink verification settings.
FACE_LOST_SECONDS = 0.8
MAX_TRACK_DISTANCE_RATIO = 0.85
TRACK_EMBEDDING_THRESHOLD = 0.25

REQUIRED_OPEN_FRAMES = 2
REQUIRED_CLOSED_FRAMES = 2
REQUIRED_REOPEN_FRAMES = 2
MAX_BLINK_CLOSED_SECONDS = 2.5


class FaceCamera:

    def __init__(self):
        initialize_database()

        # Load YuNet face detector
        self.detector = cv2.FaceDetectorYN_create(
            "face_detection_yunet_2023mar.onnx",
            "",
            (320, 320),
            0.8,
            0.3,
            5000
        )
        self._detector_input_size = (320, 320)

        # Load SFace recognizer
        self.recognizer = cv2.FaceRecognizerSF_create(
            "face_recognition_sface_2021dec.onnx",
            ""
        )

        # Load registered face gallery and L2-normalize once for fast dot products
        gallery = np.load("sface_gallery.npz")

        self.gallery_ids = gallery["ids"].astype(str)
        self.gallery_names = gallery["names"].astype(str)

        raw_embeddings = gallery["embeddings"].astype(np.float32)
        norms = np.linalg.norm(raw_embeddings, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        self.gallery_embeddings = raw_embeddings / norms

        # Load eye detector for blink verification
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_eye.xml"
        )

        # Webcam (request a 1-frame buffer to avoid stale queued frames)
        self.camera = cv2.VideoCapture(0)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.camera.isOpened():
            raise RuntimeError("Webcam not found!")

        # Thread synchronization and encoded frame cache
        self.lock = threading.Lock()
        self.frame_ready = threading.Condition(self.lock)
        self.latest_jpeg = None
        self.frame_id = 0
        self.running = True

        # Non-blocking background database logger
        self._log_queue = queue.Queue()
        self._log_thread = threading.Thread(
            target=self._log_worker,
            daemon=True
        )
        self._log_thread.start()

        # Recognition, tracking, and logging state
        self.last_logged = {}
        self.tracks = {}
        self.next_track_id = 1

        # Start camera processing thread
        self.thread = threading.Thread(
            target=self.update,
            daemon=True
        )
        self.thread.start()

        print("SFace camera system started successfully.")

    def _log_worker(self):
        while True:
            item = self._log_queue.get()
            if item is None:
                self._log_queue.task_done()
                break

            person_name, status, confidence = item
            try:
                log_access(person_name, status, confidence)
            except Exception as error:
                print("Database logging error:", error)
            finally:
                self._log_queue.task_done()

    def _queue_log(self, person_name, status, confidence):
        self._log_queue.put((person_name, status, float(confidence)))

    def detect_faces(self, frame):
        height, width = frame.shape[:2]

        # Downscale only for YuNet detection; keep original frame for SFace alignCrop
        if width > DETECT_MAX_WIDTH:
            scale = DETECT_MAX_WIDTH / float(width)
            det_width = int(round(width * scale))
            det_height = int(round(height * scale))
            det_frame = cv2.resize(
                frame,
                (det_width, det_height),
                interpolation=cv2.INTER_LINEAR
            )
            inv_scale = 1.0 / scale
        else:
            det_width, det_height = width, height
            det_frame = frame
            inv_scale = 1.0

        input_size = (det_width, det_height)
        if input_size != self._detector_input_size:
            self.detector.setInputSize(input_size)
            self._detector_input_size = input_size

        _, faces = self.detector.detect(det_frame)

        if faces is None or len(faces) == 0:
            return None

        if inv_scale != 1.0:
            faces = faces.copy()
            faces[:, :14] *= inv_scale

        return faces

    def extract_feature(self, image, face):
        aligned_face = self.recognizer.alignCrop(image, face)
        raw_feature = self.recognizer.feature(aligned_face)
        feature = raw_feature.flatten().astype(np.float32)

        norm = float(np.linalg.norm(feature))
        if norm > 0:
            feature = feature / norm

        return feature

    def identify_face(self, image, face, feature=None):
        if feature is None:
            feature = self.extract_feature(image, face)

        if len(self.gallery_embeddings) == 0:
            return "unknown", "Unknown Person", -1.0, False

        # Vectorized cosine similarity (both gallery and feature are L2-normalized)
        scores = self.gallery_embeddings @ feature
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])

        if best_score >= RECOGNITION_THRESHOLD:
            user_id = self.gallery_ids[best_index]
            name = self.gallery_names[best_index]
            return user_id, name, best_score, True

        return "unknown", "Unknown Person", best_score, False

    def create_track(self, bbox, center, feature, identity, name, similarity, matched, now):
        track_id = self.next_track_id
        self.next_track_id += 1

        self.tracks[track_id] = {
            "bbox": bbox,
            "center": center,
            "last_seen": now,
            "embedding": feature.copy(),
            "identity": identity,
            "name": name,
            "similarity": similarity,
            "matched": matched,
            "match_streak": 0,
            "blink_phase": "waiting",
            "open_eye_streak": 0,
            "closed_eye_streak": 0,
            "closed_started_at": None,
            "live": False,
            "frames_since_sface": 0
        }

        return track_id, self.tracks[track_id]

    def _can_reuse_verified_track(self, det, track, total_faces):
        # Never skip SFace when multiple faces could swap closely
        if total_faces > 1:
            return False

        if not (
            track["live"]
            and track["matched"]
            and track["match_streak"] >= REQUIRED_MATCH_FRAMES
        ):
            return False

        if track["frames_since_sface"] + 1 >= VERIFIED_RECHECK_INTERVAL:
            return False

        det_cx, det_cy = det["center"]
        det_w, det_h = det["bbox"][2], det["bbox"][3]
        track_cx, track_cy = track["center"]
        track_w, track_h = track["bbox"][2], track["bbox"][3]

        distance = float(np.hypot(det_cx - track_cx, det_cy - track_cy))
        max_distance = max(det_w, det_h, track_w, track_h) * MAX_TRACK_DISTANCE_RATIO

        return distance <= max_distance

    def match_detections_to_tracks(self, detections, now):
        candidates = []

        for det_index, det in enumerate(detections):
            det_cx, det_cy = det["center"]
            det_w, det_h = det["bbox"][2], det["bbox"][3]

            for track_id, track in self.tracks.items():
                track_cx, track_cy = track["center"]
                track_w, track_h = track["bbox"][2], track["bbox"][3]

                distance = float(np.hypot(
                    det_cx - track_cx,
                    det_cy - track_cy
                ))

                max_distance = (
                    max(det_w, det_h, track_w, track_h)
                    * MAX_TRACK_DISTANCE_RATIO
                )

                if distance > max_distance:
                    continue

                # If SFace was skipped for this already-verified track, reuse its match
                if det["feature"] is None:
                    if not det.get("can_reuse"):
                        continue
                else:
                    # Do not merge two different recognized users into one track
                    if (
                        det["matched"]
                        and track["identity"] != "unknown"
                        and det["identity"] != track["identity"]
                    ):
                        continue

                    # Check visual similarity to avoid swapping a face in place
                    similarity = float(np.dot(det["feature"], track["embedding"]))
                    if similarity < TRACK_EMBEDDING_THRESHOLD:
                        continue

                candidates.append((distance, det_index, track_id))

        candidates.sort(key=lambda item: item[0])

        assigned_detections = {}
        used_tracks = set()

        for _, det_index, track_id in candidates:
            if det_index in assigned_detections or track_id in used_tracks:
                continue

            assigned_detections[det_index] = track_id
            used_tracks.add(track_id)

        results = []

        for det_index, det in enumerate(detections):
            if det_index in assigned_detections:
                track_id = assigned_detections[det_index]
                track = self.tracks[track_id]
                track["bbox"] = det["bbox"]
                track["center"] = det["center"]
                track["last_seen"] = now

                if det["feature"] is not None:
                    track["embedding"] = det["feature"].copy()
                    track["name"] = det["name"]
                    track["similarity"] = det["similarity"]
                    track["matched"] = det["matched"]
                    track["frames_since_sface"] = 0
                else:
                    track["frames_since_sface"] += 1
                    det["identity"] = track["identity"]
                    det["name"] = track["name"]
                    det["similarity"] = track["similarity"]
                    det["matched"] = track["matched"]
            else:
                # Defensive: if no track matched, ensure we never accept an unextracted face
                if det["feature"] is None:
                    continue

                track_id, track = self.create_track(
                    det["bbox"],
                    det["center"],
                    det["feature"],
                    det["identity"],
                    det["name"],
                    det["similarity"],
                    det["matched"],
                    now
                )

            results.append((track_id, track, det))

        return results

    def prune_stale_tracks(self, now):
        expired_ids = [
            track_id
            for track_id, track in self.tracks.items()
            if now - track["last_seen"] >= FACE_LOST_SECONDS
        ]

        for track_id in expired_ids:
            del self.tracks[track_id]

    def check_blink(self, track, face_gray, now):
        # Skip expensive Haar eye detection once this visit is already verified
        if track["live"]:
            return True, None

        # Inspect only the upper face region to reduce false eye detections
        face_height, face_width = face_gray.shape[:2]
        upper_face = face_gray[0:max(1, int(face_height * 0.60)), :]

        min_eye_size = max(15, int(face_width * 0.12))

        eyes = self.eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(min_eye_size, min_eye_size)
        )

        eye_count = len(eyes)

        if eye_count >= 2:
            track["open_eye_streak"] += 1
            track["closed_eye_streak"] = 0

            if track["blink_phase"] == "waiting":
                if track["open_eye_streak"] >= REQUIRED_OPEN_FRAMES:
                    track["blink_phase"] = "open"
                    track["closed_started_at"] = None

            elif track["blink_phase"] == "closed":
                if track["open_eye_streak"] >= REQUIRED_REOPEN_FRAMES:
                    closed_duration = (
                        now - track["closed_started_at"]
                        if track["closed_started_at"] is not None
                        else 0
                    )

                    if closed_duration <= MAX_BLINK_CLOSED_SECONDS:
                        track["blink_phase"] = "open"
                        track["live"] = True
                    else:
                        # Eyes stayed missing too long; require a fresh blink
                        track["blink_phase"] = "open"

                    track["closed_started_at"] = None

        elif eye_count == 0:
            track["closed_eye_streak"] += 1
            track["open_eye_streak"] = 0

            if track["blink_phase"] == "open":
                if track["closed_eye_streak"] >= REQUIRED_CLOSED_FRAMES:
                    track["blink_phase"] = "closed"
                    track["closed_started_at"] = now

            elif track["blink_phase"] == "closed":
                if (
                    track["closed_started_at"] is not None
                    and now - track["closed_started_at"]
                    > MAX_BLINK_CLOSED_SECONDS
                ):
                    track["blink_phase"] = "waiting"
                    track["closed_started_at"] = None
                    track["closed_eye_streak"] = 0

        else:
            # Ambiguous single-eye detection: break streaks to avoid flicker
            track["open_eye_streak"] = 0
            track["closed_eye_streak"] = 0

            if (
                track["blink_phase"] == "closed"
                and track["closed_started_at"] is not None
                and now - track["closed_started_at"]
                > MAX_BLINK_CLOSED_SECONDS
            ):
                track["blink_phase"] = "waiting"
                track["closed_started_at"] = None

        return track["live"], eye_count

    def update(self):
        while self.running:
            ret, frame = self.camera.read()

            if not ret:
                time.sleep(0.02)
                continue

            now = time.time()
            height, width = frame.shape[:2]

            faces = self.detect_faces(frame)
            detections = []

            if faces is not None:
                total_faces = len(faces)
                single_track = (
                    next(iter(self.tracks.values()))
                    if len(self.tracks) == 1
                    else None
                )

                for face in faces:
                    x, y, w, h = face[:4].astype(int)

                    # Keep coordinates inside the frame
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w, width - x)
                    h = min(h, height - y)

                    if w <= 0 or h <= 0:
                        continue

                    det_stub = {
                        "bbox": (x, y, w, h),
                        "center": (x + w / 2.0, y + h / 2.0),
                        "face_gray": None,
                        "feature": None,
                        "identity": "unknown",
                        "name": "Unknown Person",
                        "similarity": 0.0,
                        "matched": False,
                        "can_reuse": False
                    }

                    # For a single already-verified face, skip SFace on intermediate frames
                    if (
                        single_track is not None
                        and self._can_reuse_verified_track(
                            det_stub, single_track, total_faces
                        )
                    ):
                        det_stub["can_reuse"] = True
                        detections.append(det_stub)
                        continue

                    # Full SFace extraction and vectorized gallery match
                    feature = self.extract_feature(frame, face)
                    identity, name, similarity, matched = self.identify_face(
                        frame, face, feature
                    )

                    det_stub["feature"] = feature
                    det_stub["identity"] = identity
                    det_stub["name"] = name
                    det_stub["similarity"] = similarity
                    det_stub["matched"] = matched
                    detections.append(det_stub)

            tracked_faces = self.match_detections_to_tracks(detections, now)

            for _, track, det in tracked_faces:
                x, y, w, h = det["bbox"]
                identity = det["identity"]
                name = det["name"]
                similarity = det["similarity"]
                matched = det["matched"]

                # Count consecutive matching frames per tracked face
                if det["feature"] is not None:
                    if matched:
                        if track["identity"] == identity:
                            track["match_streak"] += 1
                        else:
                            track["identity"] = identity
                            track["match_streak"] = 1
                    else:
                        track["identity"] = "unknown"
                        track["match_streak"] = 0

                stable_match = (
                    matched
                    and track["match_streak"] >= REQUIRED_MATCH_FRAMES
                )

                # Skip grayscale conversion and eye cascade when already live
                if track["live"]:
                    is_live, eye_count = True, None
                else:
                    face_crop = frame[y:y + h, x:x + w]
                    face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    is_live, eye_count = self.check_blink(track, face_gray, now)

                # Determine access status
                if not is_live:
                    label = "PLEASE BLINK TO VERIFY"
                    color = (0, 165, 255)
                elif matched and not stable_match:
                    label = "VERIFYING IDENTITY..."
                    color = (0, 165, 255)
                elif stable_match:
                    label = "ACCESS GRANTED: " + name
                    color = (0, 255, 0)
                else:
                    label = "ACCESS DENIED: UNKNOWN"
                    color = (0, 0, 255)

                # Queue database log after liveness verification (30s cooldown)
                if is_live and (stable_match or not matched):
                    log_key = identity if stable_match else "unknown"

                    if now - self.last_logged.get(log_key, 0) >= 30:
                        status = "Granted" if stable_match else "Denied"
                        log_name = name if stable_match else "Unknown Person"
                        self._queue_log(log_name, status, similarity)
                        self.last_logged[log_key] = now

                # Draw face rectangle and status overlays
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 15, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Similarity: {similarity:.2f}",
                    (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

                eyes_text = "Verified" if eye_count is None else str(eye_count)
                cv2.putText(
                    frame,
                    f"Eyes: {eyes_text}",
                    (x, y + h + 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )

            # Remove faces that have left the frame so blink and
            # match states reset for their next visit.
            self.prune_stale_tracks(now)

            # Encode JPEG once per processed frame and wake waiting stream clients
            success, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if success:
                jpeg_bytes = buffer.tobytes()
                with self.frame_ready:
                    self.latest_jpeg = jpeg_bytes
                    self.frame_id += 1
                    self.frame_ready.notify_all()

        print("Camera processing stopped.")

    def get_frame(self):
        with self.lock:
            return self.latest_jpeg

    def get_next_frame(self, last_frame_id=None, timeout=0.5):
        with self.frame_ready:
            if (
                self.running
                and self.latest_jpeg is None
                or (
                    self.running
                    and last_frame_id is not None
                    and self.frame_id == last_frame_id
                )
            ):
                self.frame_ready.wait(timeout=timeout)

            if self.latest_jpeg is None or self.frame_id == last_frame_id:
                return None, last_frame_id

            return self.latest_jpeg, self.frame_id

    def stop(self):
        self.running = False

        with self.frame_ready:
            self.frame_ready.notify_all()

        if self.thread.is_alive():
            self.thread.join(timeout=2)

        # Flush any queued database log entries cleanly
        self._log_queue.put(None)
        if self._log_thread.is_alive():
            self._log_thread.join(timeout=2)

        self.camera.release()

        print("Webcam released.")
