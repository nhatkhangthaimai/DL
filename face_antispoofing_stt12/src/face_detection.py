"""
Face Detection and Bounding Box Utilities
Supports MediaPipe Face Detection with landmark verification,
OpenCV Haar Cascade fallback, bounding-box temporal smoothing,
multi-face detection, blur checking, and MSU-MFSD .face annotation parsing.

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
        blur_score: float = 100.0,
        brightness_score: float = 128.0,
        quality_passed: bool = True,
        quality_reason: str = "OK",
    ):
        self.left = int(left)
        self.top = int(top)
        self.right = int(right)
        self.bottom = int(bottom)
        self.confidence = float(confidence)
        self.landmarks = landmarks or {}
        self.is_valid = bool(is_valid)
        self.reason = str(reason)
        self.blur_score = float(blur_score)
        self.brightness_score = float(brightness_score)
        self.quality_passed = bool(quality_passed)
        self.quality_reason = str(quality_reason)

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
        return (
            self.left,
            self.top,
            self.right,
            self.bottom,
            self.confidence,
            self.landmarks,
            self.is_valid,
            self.reason,
            self.blur_score,
            self.brightness_score,
            self.quality_passed,
            self.quality_reason,
        )[idx]

    def __repr__(self) -> str:
        return (
            f"DetectedFace(bbox=({self.left}, {self.top}, {self.right}, {self.bottom}), "
            f"conf={self.confidence:.2f}, valid={self.is_valid}, quality={self.quality_passed}, "
            f"blur={self.blur_score:.1f}, bright={self.brightness_score:.1f}, reason='{self.reason}')"
        )


class FaceBoundingBoxSmoother:
    """
    Applies Exponential Moving Average (EMA) smoothing to bounding box coordinates
    across consecutive video frames to eliminate detection jitter.
    Tracks center displacement to detect when a new face enters the scene.
    """

    def __init__(self, alpha: float = 0.65, min_iou: float = 0.45, max_displacement: float = 120.0):
        self.alpha = alpha
        self.min_iou = min_iou
        self.max_displacement = max_displacement
        self.prev_bbox: Optional[Tuple[float, float, float, float]] = None
        self.prev_center: Optional[Tuple[float, float]] = None
        self.has_switched_person: bool = False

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
        curr_cx = (current_bbox[0] + current_bbox[2]) / 2.0
        curr_cy = (current_bbox[1] + current_bbox[3]) / 2.0

        if self.prev_bbox is None or self.prev_center is None:
            self.prev_bbox = tuple(map(float, current_bbox))
            self.prev_center = (curr_cx, curr_cy)
            self.has_switched_person = False
            return current_bbox

        # Check displacement between consecutive frames
        dist = np.hypot(curr_cx - self.prev_center[0], curr_cy - self.prev_center[1])
        iou = self.compute_iou(self.prev_bbox, tuple(map(float, current_bbox)))

        if dist > self.max_displacement or iou < self.min_iou:
            # Significant displacement or abrupt jump: new person or sudden movement
            self.prev_bbox = tuple(map(float, current_bbox))
            self.prev_center = (curr_cx, curr_cy)
            self.has_switched_person = True
            return current_bbox

        # Same face: smooth coordinates
        self.has_switched_person = False
        smoothed = [
            self.alpha * p + (1.0 - self.alpha) * c
            for p, c in zip(self.prev_bbox, current_bbox)
        ]
        self.prev_bbox = (smoothed[0], smoothed[1], smoothed[2], smoothed[3])
        self.prev_center = ((smoothed[0] + smoothed[2]) / 2.0, (smoothed[1] + smoothed[3]) / 2.0)

        return (
            int(round(smoothed[0])),
            int(round(smoothed[1])),
            int(round(smoothed[2])),
            int(round(smoothed[3])),
        )

    def reset(self):
        self.prev_bbox = None
        self.prev_center = None
        self.has_switched_person = False


class FaceDetector:
    """
    Robust Face Detector supporting:
    - MediaPipe BlazeFace (high accuracy, continuous confidence, 6 keypoints)
    - OpenCV Haar Cascade (legacy fallback)
    - Geometric, blur, and facial landmark sanity validation
    - Multi-face detection & Single-face authentication filtering
    - Temporal bounding box smoothing
    """

    def __init__(
        self,
        backend: str = "auto",
        min_size: Tuple[int, int] = (70, 70),
        min_confidence: float = 0.60,
        min_blur_score: float = 18.0,
        min_brightness: float = 45.0,
        max_brightness: float = 225.0,
        smooth_boxes: bool = True,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
    ):
        self.min_size = min_size
        self.min_confidence = min_confidence
        self.min_blur_score = min_blur_score
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.smooth_boxes = smooth_boxes
        self.smoother = FaceBoundingBoxSmoother() if smooth_boxes else None

        self.backend = backend.lower()
        self.mp_detector = None
        self.haar_detector = None
        self.has_multiple_faces: bool = False
        self.raw_detection_count: int = 0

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

    def compute_blur_score(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
        """Computes variance of Laplacian as blur metric. Lower values indicate blur."""
        H, W = image.shape[:2]
        l, t, r, b = bbox
        l = max(0, min(W - 1, l))
        t = max(0, min(H - 1, t))
        r = max(0, min(W, r))
        b = max(0, min(H, b))

        if r <= l + 10 or b <= t + 10:
            return 0.0

        patch = image[t:b, l:r]
        if patch.ndim == 3:
            gray_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray_patch = patch

        # Resized for consistent blur scale
        gray_std = cv2.resize(gray_patch, (100, 100), interpolation=cv2.INTER_AREA)
        blur_var = cv2.Laplacian(gray_std, cv2.CV_64F).var()
        return float(blur_var)

    def compute_brightness_score(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
        """Computes mean grayscale intensity of the face region as lighting metric."""
        H, W = image.shape[:2]
        l, t, r, b = bbox
        l = max(0, min(W - 1, l))
        t = max(0, min(H - 1, t))
        r = max(0, min(W, r))
        b = max(0, min(H, b))

        if r <= l + 5 or b <= t + 5:
            return 128.0

        patch = image[t:b, l:r]
        if patch.ndim == 3:
            gray_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray_patch = patch

        return float(np.mean(gray_patch))

    def validate_face_geometry(
        self,
        image_shape: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
        landmarks: Optional[Dict[str, Tuple[int, int]]] = None,
        image: Optional[np.ndarray] = None
    ) -> Tuple[bool, str]:
        """
        Validates whether the detected bounding box and landmarks represent a realistic human face
        rather than a random background object (poster, text, door, cup, shelf).
        Does NOT reject faces presented on printed paper or screens (Anti-Spoofing checks that).
        returns: (is_valid, reason)
        """
        H, W = image_shape[:2]
        left, top, right, bottom = bbox

        w = right - left
        h = bottom - top

        # 1. Non-face minimal physical dimension (distinguish background noise from human face)
        if w < 40 or h < 40:
            return False, f"Non-face object: Dimensions too tiny ({w}x{h} < 40x40)"

        # 2. Aspect Ratio: typical frontal human face width/height is ~0.45 to 1.55
        aspect = float(w) / max(1, h)
        if aspect < 0.45 or aspect > 1.55:
            return False, f"Non-face object: Abnormal aspect ratio ({aspect:.2f} outside [0.45, 1.55])"

        # 3. Boundary bounds: ensure face is largely within frame
        clipped_w = max(0, -left) + max(0, right - W)
        clipped_h = max(0, -top) + max(0, bottom - H)
        if clipped_w > 0.40 * w or clipped_h > 0.40 * h:
            return False, "Non-face object: Heavily clipped outside camera frame"

        # 4. Landmark Sanity Verification (if landmarks available)
        if landmarks:
            re = landmarks.get("right_eye")
            le = landmarks.get("left_eye")
            nose = landmarks.get("nose")
            mouth = landmarks.get("mouth")

            if re is not None and le is not None:
                # Inter-pupillary distance
                eye_dist = np.hypot(le[0] - re[0], le[1] - re[1])
                if eye_dist < 8:
                    return False, f"Non-face object: Inter-eye distance physically implausible ({eye_dist:.1f} px)"

                # Vertical order: Eyes must be above Nose, and Nose above Mouth
                avg_eye_y = (re[1] + le[1]) / 2.0
                if nose is not None:
                    if nose[1] <= avg_eye_y:
                        return False, "Non-face object: Anatomical violation (Nose above eye level)"

                if nose is not None and mouth is not None:
                    if mouth[1] <= nose[1]:
                        return False, "Non-face object: Anatomical violation (Mouth above nose level)"

        return True, "OK"

    def check_face_quality(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        landmarks: Optional[Dict[str, Tuple[int, int]]] = None
    ) -> Tuple[bool, str, Dict[str, float]]:
        """
        Evaluates face image quality before anti-spoofing inference.
        Returns: (quality_passed, guidance_reason, metrics_dict)
        Guarantees that low quality faces (blurry, underexposed, overexposed, tiny)
        receive clear guidance instructions instead of erroneous SPOOF or LIVE verdicts.
        """
        H, W = image.shape[:2]
        left, top, right, bottom = bbox
        w = max(0, right - left)
        h = max(0, bottom - top)

        blur_val = self.compute_blur_score(image, bbox)
        brightness_val = self.compute_brightness_score(image, bbox)

        metrics = {
            "blur_score": blur_val,
            "brightness_score": brightness_val,
            "width": float(w),
            "height": float(h),
        }

        # 1. Size checks for authentication suitability
        if w < self.min_size[0] or h < self.min_size[1]:
            return False, f"Face too small ({w}x{h} px) - Please step closer to camera", metrics

        frame_area = H * W
        face_area = w * h
        if face_area < 0.012 * frame_area:
            return False, "Face too far - Please step closer to camera", metrics

        # 2. Frame boundary clipping check: > 15% out of frame
        clipped_w = max(0, -left) + max(0, right - W)
        clipped_h = max(0, -top) + max(0, bottom - H)
        if clipped_w > 0.15 * w or clipped_h > 0.15 * h:
            return False, "Face partially out of camera frame - Please center face", metrics

        # 3. Brightness checks (underexposed vs overexposed)
        if brightness_val < self.min_brightness:
            return False, f"Lighting too dark ({brightness_val:.0f}/255) - Please increase room lighting", metrics
        if brightness_val > self.max_brightness:
            return False, f"Lighting too bright / glare ({brightness_val:.0f}/255) - Please reduce glare", metrics

        # 4. Blur check
        if blur_val < self.min_blur_score:
            return False, f"Face image blurry (score {blur_val:.1f}) - Please hold still", metrics

        # 5. Pose / tilt check from landmarks
        if landmarks:
            re = landmarks.get("right_eye")
            le = landmarks.get("left_eye")
            if re is not None and le is not None:
                d_y = abs(le[1] - re[1])
                d_x = max(1e-5, abs(le[0] - re[0]))
                tilt_ratio = d_y / d_x
                if tilt_ratio > 1.40:  # > ~55 deg tilt
                    return False, "Excessive face tilt - Please face camera straight", metrics

        return True, "OK", metrics

    def detect_faces(
        self,
        image: np.ndarray,
        attendance_mode: bool = False,
        allow_multi: bool = False,
    ) -> List[DetectedFace]:
        """
        Detects faces in BGR/RGB image.
        Returns list of DetectedFace objects, sorted by area descending (largest first).
        Tracks multi-face occurrence for single-person attendance constraint.
        """
        if image is None or image.size == 0:
            if self.smoother:
                self.smoother.reset()
            self.has_multiple_faces = False
            self.raw_detection_count = 0
            return []

        H, W = image.shape[:2]
        detected_candidates: List[DetectedFace] = []

        # 1. MediaPipe detection
        if self.active_backend == "mediapipe" and self.mp_detector is not None:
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
                        landmarks["right_eye"] = (int(det.keypoints[0].x * W), int(det.keypoints[0].y * H))
                        landmarks["left_eye"] = (int(det.keypoints[1].x * W), int(det.keypoints[1].y * H))
                        landmarks["nose"] = (int(det.keypoints[2].x * W), int(det.keypoints[2].y * H))
                        landmarks["mouth"] = (int(det.keypoints[3].x * W), int(det.keypoints[3].y * H))
                        if len(det.keypoints) >= 6:
                            landmarks["right_ear"] = (int(det.keypoints[4].x * W), int(det.keypoints[4].y * H))
                            landmarks["left_ear"] = (int(det.keypoints[5].x * W), int(det.keypoints[5].y * H))

                    is_valid, reason = self.validate_face_geometry(
                        (H, W), (left, top, right, bottom), landmarks, image=image
                    )
                    q_passed, q_reason, q_metrics = self.check_face_quality(
                        image, (left, top, right, bottom), landmarks
                    )

                    face_obj = DetectedFace(
                        left=left,
                        top=top,
                        right=right,
                        bottom=bottom,
                        confidence=score,
                        landmarks=landmarks,
                        is_valid=is_valid,
                        reason=reason,
                        blur_score=q_metrics.get("blur_score", 100.0),
                        brightness_score=q_metrics.get("brightness_score", 128.0),
                        quality_passed=q_passed,
                        quality_reason=q_reason
                    )
                    detected_candidates.append(face_obj)
            except Exception:
                detected_candidates = []

        # 2. Fallback to Haar Cascade
        if not detected_candidates and self.haar_detector is not None:
            if image.ndim == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            faces_haar = self.haar_detector.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors + 2,
                minSize=self.min_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            for (x, y, w, h) in faces_haar:
                left = int(x)
                top = int(y)
                right = int(x + w)
                bottom = int(y + h)

                is_valid, reason = self.validate_face_geometry(
                    (H, W), (left, top, right, bottom), landmarks=None, image=image
                )
                q_passed, q_reason, q_metrics = self.check_face_quality(
                    image, (left, top, right, bottom), landmarks=None
                )
                face_obj = DetectedFace(
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    confidence=0.80 if is_valid else 0.40,
                    landmarks={},
                    is_valid=is_valid,
                    reason=reason,
                    blur_score=q_metrics.get("blur_score", 100.0),
                    brightness_score=q_metrics.get("brightness_score", 128.0),
                    quality_passed=q_passed,
                    quality_reason=q_reason
                )
                detected_candidates.append(face_obj)

        self.raw_detection_count = len(detected_candidates)
        if not detected_candidates:
            if self.smoother:
                self.smoother.reset()
            self.has_multiple_faces = False
            return []

        # Filter out geometrically invalid detections (non-face objects)
        valid_faces = [f for f in detected_candidates if f.is_valid]
        self.has_multiple_faces = (len(valid_faces) > 1)
        faces_to_return = valid_faces if valid_faces else detected_candidates

        # Attendance mode: sort by distance to frame center + area weight
        if attendance_mode:
            cx_img, cy_img = W / 2.0, H / 2.0
            def face_priority(f: DetectedFace) -> float:
                fcx, fcy = f.center
                dist = np.hypot(fcx - cx_img, fcy - cy_img)
                return (f.area) / (1.0 + 0.002 * dist * dist)

            faces_to_return.sort(key=face_priority, reverse=True)
            if not allow_multi:
                # Keep primary face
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
                blur_score=primary.blur_score,
                brightness_score=primary.brightness_score,
                quality_passed=primary.quality_passed,
                quality_reason=primary.quality_reason
            )

        return faces_to_return

    def reset(self):
        """Resets temporal smoothing history and tracking state."""
        if self.smoother:
            self.smoother.reset()
        self.has_multiple_faces = False
        self.raw_detection_count = 0

    def close(self):
        """Releases underlying MediaPipe detector resources cleanly to prevent C++ thread deadlock on Windows."""
        if hasattr(self, "mp_detector") and self.mp_detector is not None:
            try:
                self.mp_detector.close()
            except Exception:
                pass
            self.mp_detector = None

    def __del__(self):
        self.close()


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
    Preserves 1:1 square aspect ratio to avoid facial distortion during resize.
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

    # Make square expansion centered on original bounding box
    side = max(bw, bh)
    margin = int(side * margin_ratio)
    total_side = side + 2 * margin

    cx = (left + right) // 2
    cy = (top + bottom) // 2

    crop_x1 = max(0, cx - total_side // 2)
    crop_y1 = max(0, cy - total_side // 2)
    crop_x2 = min(W, cx + total_side // 2)
    crop_y2 = min(H, cy + total_side // 2)

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None, (0, 0, 0, 0)

    face_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    if face_crop.size == 0:
        return None, (crop_x1, crop_y1, crop_x2, crop_y2)

    resized_face = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_AREA)
    return resized_face, (crop_x1, crop_y1, crop_x2, crop_y2)
