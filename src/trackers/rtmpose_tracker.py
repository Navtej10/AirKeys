import os
import time
import urllib.request
import zipfile
import hashlib
from dataclasses import dataclass, field
from typing import Any, List, Optional
import numpy as np
import cv2

try:
    import onnxruntime as ort
    from rtmlib import RTMDet, RTMPose
    _RTMPOSE_AVAILABLE = True
except ImportError:
    ort = None
    RTMDet = None
    RTMPose = None
    _RTMPOSE_AVAILABLE = False

from .. import config
from .base import (
    BaseHandTracker,
    Fingertip,
    FrameResult,
    HandSkeleton,
    Landmark,
    build_hand_outputs,
)


class RTMPoseTracker(BaseHandTracker):
    """
    Two-stage hand tracker using rtmlib (RTMDet + RTMPose).
    Matches the MediaPipe hand tracker interface.
    """
    
    DETECT_EVERY_N = getattr(config, 'DETECT_EVERY_N', 10)
    MAX_HANDS = getattr(config, 'NUM_HANDS', 2)

    def __init__(self, model_path: Optional[str] = None):
        if not _RTMPOSE_AVAILABLE:
            raise ImportError(
                "RTMPoseTracker requires `rtmlib` and `onnxruntime`. "
                "Install them or run with `--tracker mediapipe`."
            )
        self._ensure_models_downloaded()
        
        # Determine the best provider
        available_providers = ort.get_available_providers()
        if 'CUDAExecutionProvider' in available_providers:
            self.device = 'cuda'
            self.backend = 'onnxruntime'
            print("RTMPoseTracker: Using CUDAExecutionProvider")
        else:
            self.device = 'cpu'
            self.backend = 'onnxruntime'
            print("RTMPoseTracker: Using CPUExecutionProvider")

        det_path = os.path.join(config.PROJECT_ROOT, "models", "rtmpose", "det.onnx")
        pose_path = os.path.join(config.PROJECT_ROOT, "models", "rtmpose", "pose.onnx")

        self.det_model = RTMDet(det_path, model_input_size=(320, 320), backend=self.backend, device=self.device)
        self.pose_model = RTMPose(pose_path, model_input_size=(256, 256), backend=self.backend, device=self.device)

        self.frame_count = 0
        self.last_bboxes = []
        
    def _ensure_models_downloaded(self):
        models_dir = os.path.join(config.PROJECT_ROOT, "models", "rtmpose")
        os.makedirs(models_dir, exist_ok=True)
        
        det_onnx = os.path.join(models_dir, "det.onnx")
        pose_onnx = os.path.join(models_dir, "pose.onnx")
        
        # Download URLs (from rtmlib Hand lightweight mode)
        det_url = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip"
        pose_url = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"
        
        # Simple size check / existence
        def download_and_extract(url, target_name):
            if os.path.exists(target_name) and os.path.getsize(target_name) > 1024 * 1024:
                return # Already downloaded
            print(f"Downloading {url} ...")
            zip_path = target_name + ".zip"
            urllib.request.urlretrieve(url, zip_path)
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                # Find the ONNX file
                onnx_files = [f for f in zip_ref.namelist() if f.endswith('.onnx')]
                if onnx_files:
                    with zip_ref.open(onnx_files[0]) as source, open(target_name, "wb") as target:
                        target.write(source.read())
            os.remove(zip_path)
            print(f"Extracted {target_name}")

        download_and_extract(det_url, det_onnx)
        download_and_extract(pose_url, pose_onnx)

    def process(self, frame_bgr: Any, timestamp_ms: int) -> FrameResult:
        h, w = frame_bgr.shape[:2]
        now = time.time()
        
        # 1. Detector stage (with skipping)
        run_detector = (
            self.frame_count == 0 or 
            self.frame_count % self.DETECT_EVERY_N == 0 or 
            len(self.last_bboxes) == 0
        )
        
        bboxes = []
        if run_detector:
            det_bboxes = self.det_model(frame_bgr)
            # Sort by score (descending) and take top MAX_HANDS
            if len(det_bboxes) > 0:
                det_bboxes = np.array(det_bboxes)
                # Ensure we have the right shape, RTMDet returns [N, 5] (x1, y1, x2, y2, score)
                if det_bboxes.shape[1] == 5:
                    det_bboxes = det_bboxes[det_bboxes[:, 4].argsort()[::-1]]
                    bboxes = det_bboxes[:self.MAX_HANDS, :4].tolist()
        else:
            bboxes = self.last_bboxes
            
        self.frame_count += 1
        
        if not bboxes:
            self.last_bboxes = []
            return FrameResult(fingertips=[], num_hands_detected=0)
            
        # 2. Pose stage
        keypoints, scores = self.pose_model(frame_bgr, bboxes=bboxes)
        
        # 3. Post-process (update bboxes for next frame and build output)
        next_bboxes = []
        fingertips_out: List[Fingertip] = []
        hands_out: List[HandSkeleton] = []
        num_hands = len(keypoints)
        
        for kpts, kpt_scores in zip(keypoints, scores):
            # Derive bbox for next frame with 30% padding
            xs, ys = kpts[:, 0], kpts[:, 1]
            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()
            bw, bh = xmax - xmin, ymax - ymin
            
            # 30% padding on each side
            pad_w = bw * 0.3
            pad_h = bh * 0.3
            next_bboxes.append([
                max(0, xmin - pad_w), 
                max(0, ymin - pad_h), 
                min(w, xmax + pad_w), 
                min(h, ymax + pad_h)
            ])
            
            # Infer Handedness using cross product
            # MediaPipe order: 0=wrist, 5=index MCP, 17=pinky MCP
            wrist = kpts[0]
            index_mcp = kpts[5]
            pinky_mcp = kpts[17]
            
            v1 = index_mcp - wrist
            v2 = pinky_mcp - wrist
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            
            # Assuming frame is horizontally mirrored (as in main.py laptop/desktop standard)
            # A mirrored right hand has pinky to the left -> negative cross product
            hand_label = "Right" if cross < 0 else "Left"

            landmarks = [
                Landmark(
                    x=float(kpts[idx, 0] / w),
                    y=float(kpts[idx, 1] / h),
                    z=0.0,
                    score=float(kpt_scores[idx]),
                )
                for idx in range(len(kpts))
            ]
            skeleton, hand_tips = build_hand_outputs(hand_label, landmarks, now)
            hands_out.append(skeleton)
            fingertips_out.extend(hand_tips)
                
        self.last_bboxes = next_bboxes

        return FrameResult(
            fingertips=fingertips_out,
            hands=hands_out,
            num_hands_detected=num_hands
        )

    def close(self):
        # rtmlib doesn't require explicit close
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

# For backward compatibility
HandTracker = RTMPoseTracker


if __name__ == "__main__":
    # Small demo
    tracker = RTMPoseTracker()
    cap = cv2.VideoCapture(0)
    
    fps = 0
    frame_cnt = 0
    t0 = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        
        t1 = time.time()
        res = tracker.process(frame, int(t1*1000))
        t2 = time.time()
        
        frame_cnt += 1
        if frame_cnt % 60 == 0:
            print(f"[Frame {frame_cnt}] Total pipeline latency: {(t2-t1)*1000:.1f} ms | Hands: {res.num_hands_detected}")
            
        # Draw keypoints (just fingertips for demo)
        h, w = frame.shape[:2]
        for tip in res.fingertips:
            px, py = int(tip.x * w), int(tip.y * h)
            color = (0, 255, 0) if tip.hand_label == "Right" else (255, 0, 0)
            cv2.circle(frame, (px, py), 5, color, -1)
            cv2.putText(frame, tip.finger_name[:1], (px+5, py-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
        # FPS
        elapsed = time.time() - t0
        if elapsed > 1.0:
            fps = frame_cnt / elapsed
            frame_cnt = 0
            t0 = time.time()
            
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        cv2.imshow("RTMPose Tracker Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
