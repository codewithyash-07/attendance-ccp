import time
import cv2
import numpy as np


class FaceAttendanceRecognizer:
    def __init__(self, accept_threshold=0.60, review_threshold=0.45):
        self.accept_threshold = accept_threshold
        self.review_threshold = review_threshold
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.mean_face = None
        self.proj_basis = None

    def detect_faces(self, image_bgr, min_size=(55, 55)):
        if image_bgr is None or image_bgr.size == 0:
            return []
        gray = self.clahe.apply(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
        boxes = self.face_cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=min_size)
        detections = []
        for (x, y, w, h) in boxes:
            pw, ph = int(0.08 * w), int(0.08 * h)
            x1, y1 = max(0, x - pw), max(0, y - ph)
            x2, y2 = min(image_bgr.shape[1], x + w + pw), min(image_bgr.shape[0], y + h + ph)
            detections.append({"bbox": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)), "face_crop": image_bgr[y1:y2, x1:x2]})
        return detections

    def check_image_quality(self, face_bgr):
        gray = cv2.cvtColor(cv2.resize(face_bgr, (96, 96)), cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        is_blurry = blur_var < 10.0
        is_dark = brightness < 28.0
        return {
            "blur_score": round(blur_var, 2),
            "brightness": round(brightness, 2),
            "is_low_quality": bool(is_blurry or is_dark),
            "quality_flag": "BLURRY" if is_blurry else ("LOW_LIGHT" if is_dark else "OK"),
        }

    def _raw_descriptor(self, face_bgr):
        face = cv2.resize(face_bgr, (64, 64))
        gray = self.clahe.apply(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)).astype(np.float32)
        # Focus on central biometric region (eyes, nose, upper cheek) to resist mask/cap occlusion
        core = gray[8:56, 8:56]
        vec = cv2.resize(core, (24, 24)).ravel()
        vec = (vec - np.mean(vec)) / (np.std(vec) + 1e-6)
        return vec.astype(np.float32)  # 576-D

    def fit_subspace(self, labeled_image_lists):
        """Fits a 128-D discriminative PCA + class-centering subspace from enrollment images."""
        X, y = [], []
        for cid, imgs in enumerate(labeled_image_lists):
            for im in imgs:
                crop = (self.detect_faces(im, (40, 40)) or [{"face_crop": im}])[0]["face_crop"]
                X.append(self._raw_descriptor(crop))
                y.append(cid)
        X = np.stack(X, axis=0)
        y = np.array(y)
        self.mean_face = np.mean(X, axis=0)
        Xc = X - self.mean_face

        # SVD PCA basis (top 96 components excluding top-3 lighting-dominated axes)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        pca_basis = vt[2:98].T  # (576, 96)
        Z = Xc @ pca_basis

        # Fisher discriminant enhancement
        classes = np.unique(y)
        Sw = np.eye(Z.shape[1], dtype=np.float32) * 1.5
        Sb = np.zeros((Z.shape[1], Z.shape[1]), dtype=np.float32)
        overall_mean = np.mean(Z, axis=0)
        for c in classes:
            Zc = Z[y == c]
            mc = np.mean(Zc, axis=0)
            diff_w = Zc - mc
            Sw += diff_w.T @ diff_w
            diff_b = (mc - overall_mean).reshape(-1, 1)
            Sb += len(Zc) * (diff_b @ diff_b.T)
        eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
        order = np.argsort(-np.real(eigvals))[:64]
        lda_mat = np.real(eigvecs[:, order]).astype(np.float32)

        # Combine 64-D LDA + 64-D PCA = 128-D compact biometric embedding
        self.proj_basis = np.hstack([pca_basis @ lda_mat, pca_basis[:, :64]]).astype(np.float32)

    def extract_embedding(self, face_bgr):
        raw = self._raw_descriptor(face_bgr)
        if self.proj_basis is not None:
            emb = (raw - self.mean_face) @ self.proj_basis
        else:
            emb = raw[:128]
        norm = np.linalg.norm(emb)
        return (emb / norm if norm > 0 else emb).astype(np.float32)

    def build_enrollment_template(self, face_images_bgr):
        embs = [self.extract_embedding((self.detect_faces(im, (40, 40)) or [{"face_crop": im}])[0]["face_crop"]) for im in face_images_bgr]
        c = np.mean(np.stack(embs, axis=0), axis=0)
        n = np.linalg.norm(c)
        return c / n if n > 0 else c

    def identify_face(self, face_bgr, enrolled_templates):
        t0 = time.time()
        quality = self.check_image_quality(face_bgr)
        q_emb = self.extract_embedding(face_bgr)
        if not enrolled_templates:
            return {"decision": "UNKNOWN_REJECTED", "student_id": "UNKNOWN", "full_name": "Unknown Person", "similarity": 0.0, "quality": quality, "latency_ms": 0.0}
        best_score, best_student = -1.0, None
        for tpl in enrolled_templates:
            sc = float(np.dot(q_emb, tpl["embedding"]))
            if sc > best_score:
                best_score, best_student = sc, tpl
        if best_score >= self.accept_threshold and not quality["is_low_quality"]:
            dec = "ACCEPTED"
        elif best_score >= self.review_threshold:
            dec = "MANUAL_REVIEW"
        else:
            dec = "UNKNOWN_REJECTED"
        return {
            "decision": dec,
            "student_id": best_student["student_id"] if dec != "UNKNOWN_REJECTED" else "UNKNOWN",
            "full_name": best_student["full_name"] if dec != "UNKNOWN_REJECTED" else "Unknown Person",
            "similarity": round(best_score, 4),
            "quality": quality,
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }
