import cv2
import numpy as np
from skimage.feature import local_binary_pattern


class DualLivenessDetector:
    def __init__(self, passive_threshold=0.48, motion_threshold=0.48):
        self.passive_threshold = passive_threshold
        self.motion_threshold = motion_threshold

    def passive_texture_score(self, face_bgr):
        if face_bgr is None or face_bgr.size == 0:
            return 0.0, {}
        face = cv2.resize(face_bgr, (128, 128))
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        # 1. Printed photo blur penalty
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        sharp_score = np.clip((lap_var - 15.0) / 80.0, 0.0, 1.0)

        # 2. Screen moire & horizontal replay scanline detection
        fshift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
        mag = np.log1p(np.abs(fshift))
        y, x = np.ogrid[:128, :128]
        dist = np.sqrt((x - 64) ** 2 + (y - 64) ** 2)
        ring = mag[(dist >= 20) & (dist <= 58)]
        peak_ratio = float(np.max(ring) / (np.mean(ring) + 1e-6))
        moire_pen = np.clip((peak_ratio - 2.15) * 1.2, 0.0, 0.75)

        # Row-wise periodic scanline energy (catches video replay horizontal scanlines)
        row_profile = np.mean(gray.astype(np.float32), axis=1)
        row_fft = np.abs(np.fft.rfft(row_profile - np.mean(row_profile)))
        scanline_ratio = float(np.max(row_fft[15:]) / (np.mean(row_fft[1:]) + 1e-6))
        scanline_pen = np.clip((scanline_ratio - 3.2) * 0.35, 0.0, 0.65)

        # 3. Compression tone quantization & specular glare
        unique_tones = len(np.unique(gray[::2, ::2]))
        quant_score = np.clip((unique_tones - 22.0) / 70.0, 0.0, 1.0)
        glare_ratio = float(np.mean(gray > 240))
        glare_pen = np.clip(glare_ratio * 4.0, 0.0, 0.55)

        # 4. LBP micro-texture
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
        ent = -np.sum((hist + 1e-8) * np.log2(hist + 1e-8))
        lbp_score = np.clip((ent - 1.9) / 1.1, 0.0, 1.0)

        score = float(np.clip(0.35 * sharp_score + 0.35 * quant_score + 0.30 * lbp_score - moire_pen - scanline_pen - glare_pen, 0.0, 1.0))
        return score, {"laplacian_var": round(lap_var, 2), "fft_peak_ratio": round(peak_ratio, 3), "scanline_ratio": round(scanline_ratio, 2), "passive_score": round(score, 3)}

    def active_challenge_score(self, face_frames_bgr):
        if not face_frames_bgr or len(face_frames_bgr) < 2:
            return 0.0, {}
        grays = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 96)).astype(np.float32) for f in face_frames_bgr]
        # Align global translation so rigid planar video-replay shifts cancel out
        f0, f1 = grays[0], grays[-1]
        shift, _ = cv2.phaseCorrelate(f0, f1)
        M = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
        f1_aligned = cv2.warpAffine(f1, M, (96, 96), borderMode=cv2.BORDER_REPLICATE)

        non_rigid_diff = float(np.mean(np.abs(f1_aligned[12:84, 12:84] - f0[12:84, 12:84])))
        eye_band = [float(np.std(g[22:46, 18:78])) for g in [f0, f1_aligned]]
        eye_change = abs(eye_band[-1] - eye_band[0])

        score = float(np.clip(0.60 * np.clip((non_rigid_diff - 3.5) / 12.0, 0.0, 1.0) + 0.40 * np.clip(eye_change / 2.8, 0.0, 1.0), 0.0, 1.0))
        return score, {"non_rigid_delta": round(non_rigid_diff, 3), "eye_struct_delta": round(eye_change, 3), "active_score": round(score, 3)}

    def evaluate(self, face_bgr, frame_sequence=None, mode="hybrid"):
        p_score, p_info = self.passive_texture_score(face_bgr)
        if mode == "passive" or not frame_sequence or len(frame_sequence) < 2:
            return {"mode": "passive", "is_live": bool(p_score >= self.passive_threshold), "liveness_score": round(p_score, 3), "details": p_info}
        a_score, a_info = self.active_challenge_score(frame_sequence)
        if mode == "active":
            return {"mode": "active", "is_live": bool(a_score >= self.motion_threshold), "liveness_score": round(a_score, 3), "details": a_info}
        h_score = round(0.50 * p_score + 0.50 * a_score, 3)
        passed = (p_score >= 0.42) and (a_score >= 0.42) and (h_score >= 0.48)
        return {"mode": "hybrid", "is_live": bool(passed), "liveness_score": h_score, "details": {**p_info, **a_info, "hybrid_score": h_score}}
