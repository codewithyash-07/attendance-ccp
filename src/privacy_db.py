import os
import json
import sqlite3
from datetime import datetime, timedelta
import numpy as np
from cryptography.fernet import Fernet


class PrivacyBiometricDB:
    def __init__(self, db_path="data/attendance_secure.db", key_path="data/secret.key", retention_days=90):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self.key_path = key_path
        self.retention_days = retention_days
        self.cipher = self._load_or_create_key()
        self._init_tables()

    def _load_or_create_key(self):
        if os.path.exists(self.key_path):
            with open(self.key_path, "rb") as f:
                key = f.read()
        else:
            key = Fernet.generate_key()
            with open(self.key_path, "wb") as f:
                f.write(key)
        return Fernet(key)

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_tables(self):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    section TEXT NOT NULL,
                    consent_given INTEGER NOT NULL,
                    enrolled_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    encrypted_embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    course_code TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    liveness_passed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    UNIQUE(student_id, course_code, date_str)
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS access_audit_logs (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_id TEXT,
                    details TEXT
                )
            """)
            conn.commit()

    def log_access(self, actor, action, target_id="", details=""):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO access_audit_logs (timestamp, actor, action, target_id, details) VALUES (?, ?, ?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), actor, action, target_id, details),
            )
            conn.commit()

    def enroll_student(self, student_id, full_name, section, embedding_vec, consent_given=True, actor="Admin"):
        if not consent_given:
            raise ValueError("Cannot enroll student without explicit written consent.")

        vec = np.asarray(embedding_vec, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        encrypted_blob = self.cipher.encrypt(vec.tobytes())
        now = datetime.now()
        expires = now + timedelta(days=self.retention_days)

        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO students
                (student_id, full_name, section, consent_given, enrolled_at, expires_at, encrypted_embedding, embedding_dim)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id.strip(),
                full_name.strip(),
                section.strip(),
                1,
                now.isoformat(timespec="seconds"),
                expires.isoformat(timespec="seconds"),
                encrypted_blob,
                int(vec.shape[0]),
            ))
            conn.commit()

        self.log_access(actor, "ENROLL_TEMPLATE", student_id, f"Encrypted {vec.shape[0]}D template stored; expires {expires.date()}")

    def get_active_templates(self, actor="RecognitionEngine"):
        """Decrypts only non-expired, consented student embeddings in memory."""
        now_iso = datetime.now().isoformat(timespec="seconds")
        templates = []
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT student_id, full_name, section, expires_at, encrypted_embedding, embedding_dim
                FROM students
                WHERE consent_given = 1 AND expires_at > ?
            """, (now_iso,)).fetchall()

        for sid, name, sec, exp, blob, dim in rows:
            raw_bytes = self.cipher.decrypt(blob)
            vec = np.frombuffer(raw_bytes, dtype=np.float32)
            templates.append({
                "student_id": sid,
                "full_name": name,
                "section": sec,
                "expires_at": exp,
                "embedding": vec,
            })

        self.log_access(actor, "READ_TEMPLATES", "ALL_ACTIVE", f"Loaded {len(templates)} active encrypted templates")
        return templates

    def mark_attendance(self, student_id, full_name, course_code, confidence, liveness_passed, status="PRESENT"):
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        ts_str = now.isoformat(timespec="seconds")

        with self._connect() as conn:
            cur = conn.cursor()
            existing = cur.execute(
                "SELECT log_id, status FROM attendance_logs WHERE student_id=? AND course_code=? AND date_str=?",
                (student_id, course_code, date_str),
            ).fetchone()
            if existing:
                return False, f"Already marked ({existing[1]}) for {course_code} today."

            cur.execute("""
                INSERT INTO attendance_logs
                (student_id, full_name, course_code, date_str, timestamp, confidence, liveness_passed, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (student_id, full_name, course_code, date_str, ts_str, float(confidence), int(liveness_passed), status))
            conn.commit()

        self.log_access("AttendanceSystem", "MARK_ATTENDANCE", student_id, f"{course_code} | {status} | conf={confidence:.3f}")
        return True, f"Marked {status} for {full_name} ({student_id})."

    def delete_student_data(self, student_id, actor="DataProtectionOfficer"):
        """Supports right-to-erasure / withdrawal of consent."""
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM students WHERE student_id=?", (student_id,))
            deleted_bio = cur.rowcount
            cur.execute("DELETE FROM attendance_logs WHERE student_id=?", (student_id,))
            deleted_att = cur.rowcount
            conn.commit()

        self.log_access(actor, "DELETE_STUDENT_DATA", student_id, f"Removed {deleted_bio} template & {deleted_att} attendance rows")
        return deleted_bio > 0

    def purge_expired_templates(self):
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM students WHERE expires_at <= ?", (now_iso,))
            removed = cur.rowcount
            conn.commit()
        if removed > 0:
            self.log_access("RetentionCron", "PURGE_EXPIRED", "EXPIRED_BATCH", f"Purged {removed} expired templates")
        return removed