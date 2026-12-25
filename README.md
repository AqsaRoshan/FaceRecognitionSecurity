# FaceGuard – AI-Based Face Recognition Security System

An AI-powered face recognition security system built using Python, OpenCV and Flask. FaceGuard identifies registered individuals, monitors access attempts and provides a web-based security dashboard.

## Features

- **Face Detection:** Detects faces using the YuNet model.
- **Face Recognition:** Recognizes registered users using the SFace model.
- **Live Camera Monitoring:** Displays real-time camera footage.
- **User Management:** Register and remove users through the admin dashboard.
- **Access Monitoring:** Records successful and denied access attempts.
- **Security Alerts:** Displays alerts for unknown individuals.
- **Analytics Dashboard:** Displays access statistics and activity.
- **CSV Export:** Download access records for further analysis.
- **Database Integration:** Stores access records using SQLite.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Face detection and recognition |
| YuNet | Face detection model |
| SFace | Face recognition model |
| Flask | Web application framework |
| SQLite | Database management |
| HTML, CSS, JavaScript | Dashboard interface |
| NumPy | Numerical operations |

## Project Structure

```text
FaceRecognitionSecurity/
│
├── templates/
│   └── index.html
│
├── app.py
├── camera.py
├── database.py
├── enroll.py
├── train.py
├── recognize.py
├── build_sface_gallery.py
├── detect_test.py
│
├── requirements.txt
│
├── face_detection_yunet_2023mar.onnx
└── face_recognition_sface_2021dec.onnx
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AqsaRoshan/FaceRecognitionSecurity.git
```

### 2. Open the project folder

```bash
cd FaceRecognitionSecurity
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

### 7. Open the dashboard

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## Important Notes

- A working webcam is required for live face monitoring and enrollment.
- The ONNX model files are included in this repository.
- Face image datasets and locally generated database/gallery files are not included. Register users on the local system before testing recognition.
- Camera access must be allowed by the operating system.

## Project Purpose

The objective of FaceGuard is to demonstrate how AI-based face recognition can be integrated with a web-based security management system to monitor access, identify registered users and record suspicious access attempts.

## Future Improvements

- Enhanced anti-spoofing and liveness detection.
- Improved recognition accuracy under different lighting conditions.
- Additional authentication and administrator security controls.
- Deployment for network-based access monitoring.

---

**Project:** FaceGuard – AI-Based Face Recognition Security System

**Repository:** [GitHub – FaceRecognitionSecurity](https://github.com/AqsaRoshan/FaceRecognitionSecurity)
