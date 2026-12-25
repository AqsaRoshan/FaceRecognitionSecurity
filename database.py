
import sqlite3
from datetime import datetime


def initialize_database():
    conn = sqlite3.connect("security.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS access_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_name TEXT,
            status TEXT,
            confidence REAL,
            timestamp TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS security_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_type TEXT,
            description TEXT,
            timestamp TEXT
        )
    """)

    conn.commit()
    conn.close()


def log_access(person_name, status, confidence):
    conn = sqlite3.connect("security.db")
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO access_logs
        (person_name, status, confidence, timestamp)
        VALUES (?, ?, ?, ?)
    """, (person_name, status, confidence, timestamp))

    if status == "Denied":
        cursor.execute("""
            INSERT INTO security_alerts
            (alert_type, description, timestamp)
            VALUES (?, ?, ?)
        """, (
            "Unknown Person Detected",
            "An unregistered person was detected by the camera.",
            timestamp
        ))

    conn.commit()
    conn.close()
