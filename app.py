import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.privacy_db import PrivacyBiometricDB
from src.recognizer import FaceAttendanceRecognizer
from src.liveness import DualLivenessDetector
from src.dataset_manager import BenchmarkDatasetManager

st.set_page_config(page_title="AI Automated Attendance System (CCP)", layout="wide")

st.title("Automated Classroom Attendance System via Face Recognition")
st.caption("BSCS-5B Complex Computing Problem — Department of Computer Science, Bahria University Lahore Campus")

# Initialize backend modules
if "db" not in st.session_state:
    st.session_state["db"] = PrivacyBiometricDB()

db = st.session_state["db"]

# Sidebar Operating Point & Security Controls
st.sidebar.header("1. Operating Point & Thresholds")
accept_thresh = st.sidebar.slider("Accept Cosine Threshold (τ_accept)", 0.65, 0.92, 0.78, 0.01)
review_thresh = st.sidebar.slider("Manual Review Threshold (τ_review)", 0.55, 0.80, 0.68, 0.01)
liveness_mode = st.sidebar.selectbox("Anti-Spoofing Strategy", ["passive", "hybrid", "active"])
passive_thresh = st.sidebar.slider("Liveness Score Threshold", 0.30, 0.80, 0.52, 0.02)

st.sidebar.header("2. Quick Benchmark Seeding")
if st.sidebar.button("Seed 30 Consented Students (Demo DB)", use_container_width=True):
    with st.spinner("Enrolling 30 consented identities with AES-256 encrypted embeddings..."):
        ds = BenchmarkDatasetManager().load_benchmark_dataset(num_enrolled=30, num_unknown=10, num_spoof=120)
        rec_init = FaceAttendanceRecognizer(accept_threshold=accept_thresh, review_threshold=review_thresh)
        for u in ds["enrolled_users"]:
            tpl = rec_init.build_enrollment_template(u["enroll_images"])
            db.enroll_student(u["student_id"], u["full_name"], u["section"], tpl, consent_given=True, actor="BenchmarkSeeder")
        st.success("Enrolled 30 consented students (raw images discarded; encrypted 128-D templates stored).")

recognizer = FaceAttendanceRecognizer(accept_threshold=accept_thresh, review_threshold=review_thresh)
liveness_detector = DualLivenessDetector(passive_threshold=passive_thresh)

tab1, tab2, tab3 = st.tabs([
    "1. Mark Classroom Attendance",
    "2. Student Enrollment (Consent-First)",
    "3. Admin Review, CSV Export & Privacy Logs",
])

# ==================== TAB 1: ATTENDANCE MARKING ====================
with tab1:
    st.subheader("Live Classroom / Multi-Face Attendance Capture")
    c_left, c_right = st.columns([1, 2])
    with c_left:
        course_code = st.text_input("Course Code", value="CSC-412 (Artificial Intelligence)")
        input_mode = st.radio("Input Source", ["Upload Classroom / Student Photo(s)", "Webcam Live Capture"])
        uploaded_files = None
        cam_img = None
        if input_mode == "Upload Classroom / Student Photo(s)":
            uploaded_files = st.file_uploader(
                "Upload 1 or more frames (upload 2 frames for Active/Hybrid motion liveness)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
        else:
            cam_img = st.camera_input("Capture Classroom / Student Frame")

    frames_bgr = []
    if uploaded_files:
        for uf in uploaded_files:
            file_bytes = np.asarray(bytearray(uf.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img is not None:
                frames_bgr.append(img)
    elif cam_img is not None:
        file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is not None:
            frames_bgr.append(img)

    if frames_bgr:
        primary_img = frames_bgr[0]
        annotated = primary_img.copy()
        templates = db.get_active_templates(actor="AttendanceDashboard")
        detections = recognizer.detect_faces(primary_img, min_size=(40, 40))

        # Fallback if cropped single face image is uploaded directly
        if not detections:
            h, w, _ = primary_img.shape
            detections = [{"bbox": (0, 0, w, h), "face_crop": primary_img}]

        results_rows = []
        for idx, det in enumerate(detections, 1):
            x, y, w, h = det["bbox"]
            crop = det["face_crop"]

            # Collect matching crop sequence across frames if multiple frames provided
            crop_seq = [crop]
            for extra_f in frames_bgr[1:]:
                extra_dets = recognizer.detect_faces(extra_f, min_size=(40, 40))
                crop_seq.append(extra_dets[0]["face_crop"] if extra_dets else extra_f)

            lv_out = liveness_detector.evaluate(crop, frame_sequence=crop_seq, mode=liveness_mode)
            rec_out = recognizer.identify_face(crop, templates)

            if not lv_out["is_live"]:
                final_status = "SPOOF_REJECTED"
                color = (0, 0, 255)
                msg = "Failed anti-spoofing check (print/screen artifact detected)"
            elif rec_out["decision"] == "ACCEPTED":
                ok, msg = db.mark_attendance(
                    rec_out["student_id"], rec_out["full_name"], course_code, rec_out["similarity"], 1, status="PRESENT"
                )
                final_status = "PRESENT" if ok else "DUPLICATE_SKIPPED"
                color = (0, 200, 0)
            elif rec_out["decision"] == "MANUAL_REVIEW":
                ok, msg = db.mark_attendance(
                    rec_out["student_id"], rec_out["full_name"], course_code, rec_out["similarity"], 1, status="FLAGGED_REVIEW"
                )
                final_status = "FLAGGED_REVIEW"
                color = (0, 180, 255)
            else:
                final_status = "UNKNOWN_REJECTED"
                color = (128, 128, 128)
                msg = "Similarity below threshold; unknown identity rejected"

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label = f"{rec_out['full_name']} ({rec_out['similarity']:.2f}) | {final_status}"
            cv2.putText(annotated, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

            results_rows.append({
                "Face #": idx,
                "Student ID": rec_out["student_id"],
                "Name": rec_out["full_name"],
                "Similarity": rec_out["similarity"],
                "Liveness Score": lv_out["liveness_score"],
                "Quality": rec_out["quality"]["quality_flag"],
                "Latency (ms)": rec_out["latency_ms"],
                "Decision": final_status,
                "Action Log": msg,
            })

        with c_right:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Detected {len(detections)} Face(s)", use_container_width=True)
            st.dataframe(pd.DataFrame(results_rows), use_container_width=True)

# ==================== TAB 2: STUDENT ENROLLMENT ====================
with tab2:
    st.subheader("Enroll New Student (Privacy-by-Design: Raw Photos Discarded Immediately)")
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        new_id = st.text_input("Roll / Enrollment Number (e.g., 03-168252-017)")
        new_name = st.text_input("Student Full Name (e.g., Yashfa Aslam)")
        new_sec = st.text_input("Section", value="BSCS-5B")
        consent_chk = st.checkbox("I confirm signed written consent has been obtained (90-day retention policy).")

    with col_e2:
        enroll_files = st.file_uploader(
            "Upload 3–10 Enrollment Images (varied angles/lighting)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if st.button("Extract Template & Enroll", type="primary"):
            if not consent_chk:
                st.error("Ethical Guardrail: Enrollment blocked without explicit participant consent.")
            elif not new_id or not new_name or not enroll_files:
                st.warning("Please enter Student ID, Full Name, and upload enrollment images.")
            else:
                imgs = []
                for ef in enroll_files:
                    arr = np.asarray(bytearray(ef.read()), dtype=np.uint8)
                    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if im is not None:
                        imgs.append(im)
                template_vec = recognizer.build_enrollment_template(imgs)
                db.enroll_student(new_id, new_name, new_sec, template_vec, consent_given=True, actor="InstructorAdmin")
                st.success(f"Enrolled {new_name} ({new_id}). Raw images discarded; 128-D AES-encrypted template stored.")

# ==================== TAB 3: ADMIN REVIEW & PRIVACY ====================
with tab3:
    st.subheader("Teacher Attendance Review, Export & Right-to-Erasure")
    with db._connect() as conn:
        att_df = pd.read_sql_query("SELECT * FROM attendance_logs ORDER BY log_id DESC", conn)
        stu_df = pd.read_sql_query(
            "SELECT student_id, full_name, section, enrolled_at, expires_at, embedding_dim FROM students", conn
        )
        aud_df = pd.read_sql_query("SELECT * FROM access_audit_logs ORDER BY audit_id DESC LIMIT 30", conn)

    st.write("### Attendance Records")
    if not att_df.empty:
        st.dataframe(att_df, use_container_width=True)
        st.download_button(
            "Export Attendance CSV",
            data=att_df.to_csv(index=False).encode("utf-8"),
            file_name="Classroom_Attendance_Export.csv",
            mime="text/csv",
        )

        # Manual override for flagged low-confidence cases
        flagged = att_df[att_df["status"] == "FLAGGED_REVIEW"]
        if not flagged.empty:
            st.write("#### Low-Confidence Cases Flagged for Manual Confirmation")
            sel_log = st.selectbox("Select Log ID to Confirm as PRESENT", flagged["log_id"].tolist())
            if st.button("Confirm Selected Attendance"):
                with db._connect() as conn:
                    conn.execute("UPDATE attendance_logs SET status='PRESENT_CONFIRMED' WHERE log_id=?", (sel_log,))
                    conn.commit()
                db.log_access("TeacherAdmin", "MANUAL_CONFIRM", str(sel_log), "Teacher manually confirmed low-confidence match")
                st.rerun()
    else:
        st.info("No attendance records marked yet.")

    st.divider()
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.write(f"### Enrolled Encrypted Templates ({len(stu_df)})")
        st.dataframe(stu_df, use_container_width=True)
        del_id = st.text_input("Enter Student ID to Permanently Erase Data")
        if st.button("Delete Student Data (Right-to-Erasure)"):
            if db.delete_student_data(del_id, actor="DataProtectionOfficer"):
                st.success(f"Permanently erased all biometric and attendance data for {del_id}.")
                st.rerun()
            else:
                st.warning("Student ID not found.")

    with c_p2:
        st.write("### Privacy & Security Audit Access Logs")
        st.dataframe(aud_df, use_container_width=True)