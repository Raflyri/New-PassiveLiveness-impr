import sys
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# Fix import path for running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import LivenessResNet
from src.augmentation import get_val_transforms
from src.preprocessing import build_mtcnn


def main():
    parser = argparse.ArgumentParser(description="Real-time Face Liveness Detection")
    parser.add_argument(
        "--model_path", 
        type=str, 
        default="results/checkpoints/best_model_combined.pth",
        help="Path to trained ResNet-18 model checkpoint"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Model
    if not Path(args.model_path).exists():
        print(f"Error: Model checkpoint not found at {args.model_path}")
        return

    model = LivenessResNet(pretrained=False).to(device)
    ckpt = torch.load(args.model_path, map_location=device)
    
    # Handle both full checkpoint dicts and state dicts directly
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
        
    model.eval()
    
    print("[WARNING] Model loaded. Accuracy depends on training data quality.")

    # 2. Setup MTCNN and Transforms
    mtcnn = build_mtcnn(device)
    val_transforms = get_val_transforms()

    # 3. Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev_time = 0

    print("Starting webcam feed... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from webcam. Exiting...")
            break

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
        prev_time = curr_time

        # Draw FPS counter
        cv2.putText(
            frame, 
            f"FPS: {int(fps)}", 
            (15, 35), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1.0, 
            (255, 255, 0),  # Cyan-ish
            2
        )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces (boxes shape: [N, 4], probs shape: [N])
        # Sometimes MTCNN throws if frame is empty/corrupt, handle gracefully
        try:
            boxes, probs = mtcnn.detect(frame_rgb)
        except Exception:
            boxes, probs = None, None

        if boxes is not None:
            for i, box in enumerate(boxes):
                if probs[i] is None or probs[i] < 0.8:
                    continue  # Ignore low-confidence face detections

                x1, y1, x2, y2 = box.astype(int)

                # Clamp bounding box to frame boundaries
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                # Crop and resize
                face_crop = frame[y1:y2, x1:x2]
                face_resized = cv2.resize(face_crop, (224, 224), interpolation=cv2.INTER_AREA)

                # Apply transforms
                face_crop_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                transformed = val_transforms(image=face_crop_rgb)
                face_tensor = transformed["image"]

                # Ensure tensor format natively
                if not isinstance(face_tensor, torch.Tensor):
                    face_tensor = torch.from_numpy(
                        face_tensor.transpose(2, 0, 1)
                    ).float()

                # Add batch dimension and move to device
                input_batch = face_tensor.unsqueeze(0).to(device)

                # Inference
                with torch.no_grad():
                    # The ResNet-18 modified head returns squeezed tensor. shape [1] -> scalar
                    output = model(input_batch)
                    score = output.item()

                if score >= 0.5:
                    label = "REAL"
                    color = (0, 255, 0)  # Green
                    conf = score * 100
                else:
                    label = "SPOOF"
                    color = (0, 0, 255)  # Red
                    conf = (1.0 - score) * 100

                text = f"{label} {conf:.1f}%"

                # Draw bounding box and text
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Put background for text to make it readable
                (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
                cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show feed
        cv2.imshow("Webcam - Liveness Detection", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
