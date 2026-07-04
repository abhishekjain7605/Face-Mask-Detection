import argparse
import time
import cv2
import numpy as np
import tensorflow as tf



# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_PATH    = "mask_detector.h5"
FACE_CASCADE  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE      = 224
CONF_THRESH   = 0.50      # minimum confidence to trust the prediction
CLASSES       = ["No Mask", "Mask"]          # must match training label order
COLORS        = {
    "Mask":    (0, 200, 0),    # green
    "No Mask": (0, 0, 220),    # red (BGR)
}
SCALE_FACTOR  = 1.1
MIN_NEIGHBORS = 5
MIN_FACE_SIZE = (60, 60)


# ─── LOAD RESOURCES ───────────────────────────────────────────────────────────
def load_model(path: str = MODEL_PATH):
    print(f"[INFO] Loading model from '{path}' …")
    return tf.keras.models.load_model(path)


def load_cascade(path: str = FACE_CASCADE):
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from: {path}")
    return cascade


# ─── INFERENCE HELPERS ────────────────────────────────────────────────────────
def preprocess_face(face_roi: np.ndarray) -> np.ndarray:
    """Resize, normalise and expand dims for model input."""
    face = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype("float32") / 255.0
    return np.expand_dims(face, axis=0)   # shape: (1, 224, 224, 3)


def predict(model, face_roi: np.ndarray):
    blob  = preprocess_face(face_roi)
    preds = model.predict(blob, verbose=0)[0]   # shape: (2,)
    idx   = int(np.argmax(preds))
    return CLASSES[idx], float(preds[idx])


# ─── DRAWING ──────────────────────────────────────────────────────────────────
def draw_result(frame: np.ndarray,
                x: int, y: int, w: int, h: int,
                label: str, conf: float) -> None:

    color = COLORS.get(label, (200, 200, 200))
    text  = f"{label} ({conf * 100:.0f}%)"

    # Box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Label background
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame,
                  (x, y - th - baseline - 8),
                  (x + tw + 4, y),
                  color, cv2.FILLED)
    cv2.putText(frame, text,
                (x + 2, y - baseline - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 205, 50), 2)


# ─── PROCESSING PIPELINE ──────────────────────────────────────────────────────
def process_frame(frame: np.ndarray, model, cascade) -> np.ndarray:

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_NEIGHBORS,
        minSize=MIN_FACE_SIZE,
    )

    for i, (x, y, w, h) in enumerate(faces, start=1):
        face_roi = frame[y:y + h, x:x + w]
        label, conf = predict(model, face_roi)

        if conf >= CONF_THRESH:
            draw_result(frame, x, y, w, h, label, conf)
            print(f"  Person {i}: {label} ({conf * 100:.0f}%)")

    return frame


# ─── MODES ────────────────────────────────────────────────────────────────────
def run_live(model, cascade, camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    print("[INFO] Starting live detection … press Q to quit, S to save frame.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Empty frame received, skipping …")
            continue

        frame = process_frame(frame, model, cascade)

        # FPS overlay
        now  = time.time()
        fps  = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        draw_fps(frame, fps)

        cv2.imshow("Face Mask Detector  [Q=quit | S=save]", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            ts   = time.strftime("%Y%m%d_%H%M%S")
            path = f"screenshot_{ts}.jpg"
            cv2.imwrite(path, frame)
            print(f"[INFO] Screenshot saved → {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Detection stopped.")


def run_image(model, cascade, image_path: str) -> None:
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    frame = process_frame(frame, model, cascade)
    ts    = time.strftime("%Y%m%d_%H%M%S")
    out   = f"result_{ts}.jpg"
    cv2.imwrite(out, frame)
    print(f"[INFO] Result saved → {out}")
    cv2.imshow("Result", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Real-Time Face Mask Detector")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a static image (skips webcam)")
    args = parser.parse_args()

    model   = load_model()
    cascade = load_cascade()

    if args.image:
        run_image(model, cascade, args.image)
    else:
        run_live(model, cascade, camera_index=args.camera)


if __name__ == "__main__":
    main()
