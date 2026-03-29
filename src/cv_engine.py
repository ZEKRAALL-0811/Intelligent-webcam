import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import logging

try:
    from src import config
except ImportError:
    import config

class CVEngine:
    def __init__(self):
        self.model_path = config.LANDMARKER_MODEL_PATH
        
        if not os.path.exists(self.model_path):
            logging.error(f"Model file not found at {self.model_path}. Please run download_models.py first.")
            self.detector = None
            return

        # Initialize the face landmarker
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE, # IMAGE mode is simpler for threading
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
    def process_frame(self, frame):
        """
        Takes an OpenCV BGR frame, runs MediaPipe Tasks, and returns (attention_score, annotated_frame).
        Score is 0.0 to 1.0.
        """
        if self.detector is None:
            return 0.0, frame, {}

        # Convert the BGR image to RGB.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        detection_result = self.detector.detect(mp_image)
        
        annotated_frame = frame.copy()
        
        if not detection_result.face_landmarks:
            return 0.0, annotated_frame, {} # No face detected
            
        face_landmarks = detection_result.face_landmarks[0]

        # Calculate Head Pose (Pitch, Yaw, Roll)
        ih, iw, _ = annotated_frame.shape
        face_3d = []
        face_2d = []
        
        # Landmark indices for head pose (Legacy indices still work)
        # 1: nose tip, 152: chin, 33: L eye L corner, 263: R eye R corner, 61: L mouth, 291: R mouth
        key_landmarks = [1, 152, 33, 263, 61, 291]
        
        for idx in key_landmarks:
            lm = face_landmarks[idx]
            x, y = int(lm.x * iw), int(lm.y * ih)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])
                
        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)
        
        # Camera internal matrix
        focal_length = 1 * iw
        cam_matrix = np.array([
            [focal_length, 0, iw/2],
            [0, focal_length, ih/2],
            [0, 0, 1]
        ])
        distortion_matrix = np.zeros((4, 1), dtype=np.float64)
        
        success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, distortion_matrix)
        rmat, jac = cv2.Rodrigues(rot_vec)
        angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)
        
        # RQDecomp returns values in ranges that need normalization to degrees
        x_pitch = angles[0] * 360
        y_yaw = angles[1] * 360
        
        # Attention heuristics
        yaw_penalty = min(abs(y_yaw) / config.CV_HEAD_YAW_MAX, 1.0)
        pitch_penalty = min(abs(x_pitch) / config.CV_HEAD_PITCH_MAX, 1.0)
        
        max_penalty = max(yaw_penalty, pitch_penalty)
        attention_score = max(0.0, 1.0 - max_penalty)
        
        # Visual debugging: Draw head pose direction and text
        nose_lm = face_landmarks[1]
        nose_2d = (int(nose_lm.x * iw), int(nose_lm.y * ih))
        p2 = (int(nose_2d[0] + y_yaw * 10), int(nose_2d[1] - x_pitch * 10))
        cv2.line(annotated_frame, nose_2d, p2, (0, 255, 0), 2)
        cv2.circle(annotated_frame, nose_2d, 5, (0, 0, 255), -1)
        
        # Add text for Yaw and Pitch metrics
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(annotated_frame, f"Yaw: {y_yaw:.1f}  Pitch: {x_pitch:.1f}", 
                    (20, 40), font, 1, (255, 255, 0), 2, cv2.LINE_AA)
        
        # Add score
        cv2.putText(annotated_frame, f"CV Score: {attention_score:.2f}",
                    (20, 80), font, 1, (0, 255, 255), 2, cv2.LINE_AA)
        
        # Prepare textual metrics for the LLM "Reasoning" Engine
        metrics = {
            "pitch": float(x_pitch),
            "yaw": float(y_yaw),
            "attentive_cv": bool(attention_score > config.CV_ATTENTION_THRESHOLD)
        }
        
        return attention_score, annotated_frame, metrics

    def release(self):
        if self.detector:
            self.detector.close()
