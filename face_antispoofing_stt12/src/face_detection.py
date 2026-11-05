"""
Face Detection and Bounding Box Utilities
Supports MediaPipe Face Detection with landmark verification,
OpenCV Haar Cascade fallback, bounding-box temporal smoothing,
and MSU-MFSD .face annotation parsing.

Author: Team STT 12
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import cv2
import numpy as np


class DetectedFace:
    """
    Structured representation of a detected face.
    Supports tuple unpacking `(left, top, right, bottom, confidence)` for backwards compatibility.
    """

    def __init__(
        self,
        left: int,
        top: int,
        right: int,
        bottom: int,
        confidence: float = 1.0,
        landmarks: Optional[Dict[str, Tuple[int, int]]] = None,
        is_valid: bool = True,
        reason: str = "OK",
    ):
        self.left = int(left)
        self.top = int(top)
        self.right = int(right)
        self.bottom = int(bottom)
        self.confidence = float(confidence)
        self.landmarks = landmarks or {}
        self.is_valid = bool(is_valid)
        self.reason = str(reason)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return float(self.width) / max(1, self.height)

    @property
    def center(self) -> Tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def __iter__(self):
        """Allows `left, top, right, bottom, conf = face`."""
        return iter((self.left, self.top, self.right, self.bottom, self.confidence))

    def __getitem__(self, idx: int):
        return (self.left, self.top, self.right, self.bottom, self.confidence)[idx]

    def __repr__(self) -> str:
        return (
            f"DetectedFace(bbox=({self.left}, {self.top}, {self.right}, {self.bottom}), "
            f"conf={self.confidence:.2f}, valid={self.is_valid}, reason='{self.reason}')"
        )


class FaceBoundingBoxSmoother:
    """
    Applies Exponential Moving Average (EMA) smoothing to bounding box coordinates
    across consecutive video frames to eliminate detection jitter.
    """

    def __init__(self, alpha: float = 0.65, min_iou: float = 0.45):
        self.alpha = alpha
        self.min_iou = min_iou
        self.prev_bbox: Optional[Tuple[float, float, float, float]] = None

    @staticmethod
    def compute_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
        boxAArea = max(1e-5, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
        boxBArea = max(1e-5, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

        iou = interArea / float(boxAArea + boxBArea - interArea)
        return float(iou)

    def smooth(self, current_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        if self.prev_bbox is None:
            self.prev_bbox = tuple(map(float, current_bbox))
            return current_bbox

        iou = self.compute_iou(self.prev_bbox, tuple(map(float, current_bbox)))
        if iou >= self.min_iou:
            # Same face in consecutive frame: smooth coordinates
            smoothed = [
                self.alpha * p + (1.0 - self.alpha) * c
                for p, c in zip(self.prev_bbox, current_bbox)
            ]
            self.prev_bbox = (smoothed[0], smoothed[1], smoothed[2], smoothed[3])
            return (
                int(round(smoothed[0])),
                int(round(smoothed[1])),
                int(round(smoothed[2])),
                int(round(smoothed[3])),
            )
        else:
            # Face shifted significantly or new face: reset
            self.prev_bbox = tuple(map(float, current_bbox))
            return current_bbox

    def reset(self):
        self.prev_bbox = None


class FaceDetector:
    """
    Robust Face Detector supporting:
    - MediaPipe BlazeFace (high accuracy, continuous confidence, 6 keypoints)
    - OpenCV Haar Cascade (legacy fallback)
    - Geometric and facial landmark sanity validation
    - Temporal bounding box smoothing
    """

    def __init__(
        self,
        backend: str = "auto",
        min_size: Tuple[int, int] = (60, 60),
        min_confidence: float = 0.60,
        smooth_boxes: bool = True,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
    ):
        self.min_size = min_size
        self.min_confidence = min_confidence
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.smooth_boxes = smooth_boxes
        self.smoother = FaceBoundingBoxSmoother() if smooth_boxes else None

        self.backend = backend.lower()
        self.mp_detector = None
        self.haar_detector = None

        # 1. Try initializing MediaPipe Face Detector
        if self.backend in ["auto", "mediapipe"]:
            self._init_mediapipe()

        # 2. Try initializing Haar Cascade (as primary or fallback)
        if self.mp_detector is None or self.backend in ["haar"]:
            self._init_haar()

        if self.mp_detector is not None:
            self.active_backend = "mediapipe"
        elif self.haar_detector is not None:
            self.active_backend = "haar"
        else:
            self.active_backend = "none"

    def _init_mediapipe(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python.vision import FaceDetector as MPFaceDetector
            from mediapipe.tasks.python.vision import FaceDetectorOptions
            from mediapipe.tasks.python import BaseOptions

            # Model path
            base_dir = Path(__file__).resolve().parent.parent
            model_path = base_dir / "models" / "blaze_face_short_range.tflite"

            if not model_path.exists():
                return

            options = FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                min_detection_confidence=float(self.min_confidence),
            )
            self.mp_detector = MPFaceDetector.create_from_options(options)
            self._mp_module = mp
        except Exception:
            self.mp_detector = None

    def _init_haar(self):
        local_model_path = Path(__file__).resolve().parent.parent / "models" / "haarcascade_frontalface_default.xml"
        cv2_path = Path(getattr(cv2.data, "haarcascades", "")) / "haarcascade_frontalface_default.xml"

        cascade_path = None
        for cand in [local_model_path, cv2_path]:
            if cand.exists():
                cascade_path = str(cand)
                break

        if cascade_path and os.path.exists(cascade_path):
            self.haar_detector = cv2.CascadeClassifier(cascade_path)
        else:
            self.haar_detector = None

    def validate_face_geometry(
        self,
        image_shape: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
        landmarks: Optional[Dict[str, Tuple[int, int]]] = None
    ) -> Tuple[bool, str]:
        """
        Validates whether the detected bounding box and landmarks represent a realistic human face
        rather than a random background object (poster, text, door, cup, shelf).
        Does NOT reject faces presented on printed paper or screens (Anti-Spoofing checks that).
        """
        H, W = image_shape[:2]
        left, top, right, bottom = bbox

        w = right - left
        h = bottom - top

        # 1. Size checks
        if w < self.min_size[0] or h < self.min_size[1]:
            return False, f"Face dimensions too small ({w}x{h} < {self.min_size[0]}x{self.min_size[1]})"

        # Face area ratio: must be at least 1.0% of frame
        frame_area = H * W
        face_area = w * h
        if face_area < 0.010 * frame_area:
            return False, f"Face area too small ({face_area/frame_area*100:.2f}% of frame)"

        # 2. Aspect Ratio: typical frontal human face width/height is ~0.60 to 1.45
        aspect = float(w) / max(1, h)
        if aspect < 0.55 or aspect > 1.45:
            return False, f"Abnormal aspect ratio ({aspect:.2f} outside [0.55, 1.45])"

        # 3. Boundary bounds
        if left < -int(0.3 * w) or top < -int(0.3 * h) or right > W + int(0.3 * w) or bottom > H + int(0.3 * h):
            return False, "Face heavily clipped outside image frame"

        # 4. Landmark Sanity Verification (if landmarks available)
        if landmarks:
            re = landmarks.get("right_eye")
            le = landmarks.get("left_eye")
            nose = landmarks.get("nose")
            mouth = landmarks.get("mouth")

            if re is not None and le is not None:
                # Inter-pupillary distance
                eye_dist = np.hypot(le[0] - re[0], le[1] - re[1])
                if eye_dist < 12:
                    return False, f"Eye distance too small ({eye_dist:.1f} px)"
                if eye_dist < 0.15 * w:
                    return False, f"Eye distance abnormally narrow ({eye_dist/w*100:.1f}% of face width)"

                # Roll tilt angle: abs angle between eyes should not be vertical (>55 deg)
                d_y = abs(le[1] - re[1])
                d_x = max(1e-5, abs(le[0] - re[0]))
                tilt_ratio = d_y / d_x
                if tilt_ratio > 1.4:  # > ~55 degrees roll tilt
                    return False, f"Excessive face tilt angle (tilt_ratio {tilt_ratio:.2f})"

                # Vertical order: Eyes must be above Nose, and Nose above Mouth
                avg_eye_y = (re[1] + le[1]) / 2.0
                if nose is not None:
                    if nose[1] <= avg_eye_y:
                        return False, "Anatomical violation: Nose is above or at eye level"

                if nose is not None and mouth is not None:
                    if mouth[1] <= nose[1]:
                        return False, "Anatomical violation: Mouth is above or at nose level"

        return True, "OK"

    def detect_faces(
        self,
        image: np.ndarray,
        attendance_mode: bool = False,
        attendance_roi: Optional[Tuple[float, float, float, float]] = None,
    ) -> List[DetectedFace]:
        """
        Detects faces in BGR/RGB image.
        Returns list of DetectedFace objects, sorted by area descending (largest first).
        If attendance_mode is True, prioritizes the primary face matching the attendance view.
        """
        if image is None or image.size == 0:
            if self.smoother:
                self.smoother.reset()
            return []

        H, W = image.shape[:2]
        detected_candidates: List[DetectedFace] = []

        # 1. MediaPipe detection
        if self.active_backend == "mediapipe" and self.mp_detector is not None:
            # MediaPipe expects RGB
            if image.ndim == 3:
                rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.shape[2] == 3 else image
            else:
                rgb_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

            mp_image = self._mp_module.Image(
                image_format=self._mp_module.ImageFormat.SRGB,
                data=rgb_img
            )

            try:
                result = self.mp_detector.detect(mp_image)
                for det in result.detections:
                    score = float(det.categories[0].score) if det.categories else 0.0
                    if score < self.min_confidence:
                        continue

                    bb = det.bounding_box
                    left = max(0, int(bb.origin_x))
                    top = max(0, int(bb.origin_y))
                    right = min(W, int(bb.origin_x + bb.width))
                    bottom = min(H, int(bb.origin_y + bb.height))

                    # Extract landmarks
                    landmarks = {}
                    if det.keypoints and len(det.keypoints) >= 4:
                        # 0: right_eye, 1: left_eye, 2: nose_tip, 3: mouth_center, 4: right_ear, 5: left_ear
                        landmarks["right_eye"] = (int(det.keypoints[0].x * W), int(det.keypoints[0].y * H))
                        landmarks["left_eye"] = (int(det.keypoints[1].x * W), int(det.keypoints[1].y * H))
                        landmarks["nose"] = (int(det.keypoints[2].x * W), int(det.keypoints[2].y * H))
                        landmarks["mouth"] = (int(det.keypoints[3].x * W), int(det.keypoints[3].y * H))
                        if len(det.keypoints) >= 6:
                            landmarks["right_ear"] = (int(det.keypoints[4].x * W), int(det.keypoints[4].y * H))
                            landmarks["left_ear"] = (int(det.keypoints[5].x * W), int(det.keypoints[5].y * H))

                    is_valid, reason = self.validate_face_geometry((H, W), (left, top, right, bottom), landmarks)

                    face_obj = DetectedFace(
                        left=left,
                        top=top,
                        right=right,
                        bottom=bottom,
                        confidence=score,
                        landmarks=landmarks,
                        is_valid=is_valid,
                        reason=reason,
                    )
                    detected_candidates.append(face_obj)
            except Exception:
                detected_candidates = []

        # 2. Fallback to Haar Cascade if MediaPipe returned no detections or failed
        if not detected_candidates and self.haar_detector is not None:
            if image.ndim == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            # Note: avoid cv2.equalizeHist on webcam as it introduces extreme contrast on room clutter
            faces_haar = self.haar_detector.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors + 2,  # slightly stricter to filter false objects
                minSize=self.min_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            for (x, y, w, h) in faces_haar:
                left = int(x)
                top = int(y)
                right = int(x + w)
                bottom = int(y + h)

                is_valid, reason = self.validate_face_geometry((H, W), (left, top, right, bottom), landmarks=None)
                face_obj = DetectedFace(
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    confidence=0.80 if is_valid else 0.40,
                    landmarks={},
                    is_valid=is_valid,
                    reason=reason,
                )
                detected_candidates.append(face_obj)

        if not detected_candidates:
            if self.smoother:
                self.smoother.reset()
            return []

        # Filter out geometrically invalid detections (non-face objects)
        valid_faces = [f for f in detected_candidates if f.is_valid]
        faces_to_return = valid_faces if valid_faces else detected_candidates

        # Attendance mode: sort by distance to frame center + area weight
        if attendance_mode:
            cx_img, cy_img = W / 2.0, H / 2.0
            def face_priority(f: DetectedFace) -> float:
                fcx, fcy = f.center
                dist = np.hypot(fcx - cx_img, fcy - cy_img)
                # Maximize area, minimize center distance
                return (f.area) / (1.0 + 0.002 * dist * dist)

            faces_to_return.sort(key=face_priority, reverse=True)
            # Retain only the primary attendance candidate
            faces_to_return = faces_to_return[:1]
        else:
            # Sort by area descending (largest face first)
            faces_to_return.sort(key=lambda f: f.area, reverse=True)

        # Apply temporal bounding box smoothing on primary face
        if self.smoother and faces_to_return:
            primary = faces_to_return[0]
            smooth_box = self.smoother.smooth((primary.left, primary.top, primary.right, primary.bottom))
            faces_to_return[0] = DetectedFace(
                left=smooth_box[0],
                top=smooth_box[1],
                right=smooth_box[2],
                bottom=smooth_box[3],
                confidence=primary.confidence,
                landmarks=primary.landmarks,
                is_valid=primary.is_valid,
                reason=primary.reason,
            )

        return faces_to_return

    def reset(self):
        """Resets temporal smoothing history."""
        if self.smoother:
            self.smoother.reset()


class FaceAnnotationReader:
    """
    Parses MSU-MFSD .face annotations generated by PittPatt SDK.
    Line format: frame_idx, left, top, right, bottom, x_left_eye, y_left_eye, x_right_eye, y_right_eye
    """

    def __init__(self, face_file_path: str):
        self.face_file_path = Path(face_file_path)
        self.annotations: Dict[int, Tuple[int, int, int, int]] = {}
        self.landmarks: Dict[int, Tuple[float, float, float, float]] = {}
        self._load()

    def _load(self):
        if not self.face_file_path.exists():
            return

        with open(self.face_file_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = [p.strip() for p in line.strip().split(",") if p.strip()]
                if len(parts) >= 5:
                    try:
                        f_idx = int(parts[0])
                        left = int(float(parts[1]))
                        top = int(float(parts[2]))
                        right = int(float(parts[3]))
                        bottom = int(float(parts[4]))
                        self.annotations[f_idx] = (left, top, right, bottom)

                        if len(parts) >= 9:
                            lx, ly, rx, ry = float(parts[5]), float(parts[6]), float(parts[7]), float(parts[8])
                            self.landmarks[f_idx] = (lx, ly, rx, ry)
                    except ValueError:
                        continue

    def get_bbox(self, frame_idx: int) -> Optional[Tuple[int, int, int, int]]:
        """Returns (left, top, right, bottom) for frame_idx, or closest annotated frame."""
        if frame_idx in self.annotations:
            return self.annotations[frame_idx]

        # Fallback to nearest frame within 5 frames
        if self.annotations:
            closest_idx = min(self.annotations.keys(), key=lambda k: abs(k - frame_idx))
            if abs(closest_idx - frame_idx) <= 5:
                return self.annotations[closest_idx]
        return None


def crop_face_with_margin(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    margin_ratio: float = 0.15,
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int]]:
    """
    Crops face region with contextual boundary margin to retain anti-spoofing cues
    (such as display edges, reflections, photo print margins).
    bbox: (left, top, right, bottom)
    returns: (cropped_and_resized_image, expanded_bbox_coordinates)
    """
    if image is None or image.size == 0:
        return None, (0, 0, 0, 0)

    H, W = image.shape[:2]
    left, top, right, bottom = bbox

    bw = right - left
    bh = bottom - top

    if bw <= 0 or bh <= 0:
        return None, (0, 0, 0, 0)

    # Expand by margin_ratio
    margin_x = int(bw * margin_ratio)
    margin_y = int(bh * margin_ratio)

    crop_x1 = max(0, left - margin_x)
    crop_y1 = max(0, top - margin_y)
    crop_x2 = min(W, right + margin_x)
    crop_y2 = min(H, bottom + margin_y)

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None, (0, 0, 0, 0)

    face_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    if face_crop.size == 0:
        return None, (crop_x1, crop_y1, crop_x2, crop_y2)

    resized_face = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_AREA)
    return resized_face, (crop_x1, crop_y1, crop_x2, crop_y2)
