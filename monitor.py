import cv2
import cv2.data
import threading
import queue
import time
import os

SAVE_DIR = "detected_faces"
FACE_PADDING = 50
MATCH_IOU_THRESHOLD = 0.3
GONE_TIMEOUT = 1.0
NOTIFICATION_FRAME_THRESHOLD = 3
MAX_SAVED_IMAGES = 25


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def compute_iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = a[2] * a[3]
    area_b = b[2] * b[3]
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0


class FaceMonitor:
    def __init__(self):
        self.notifications_queue = queue.Queue()
        self.tracked_faces = []
        self.running = False
        self._threads = []

    def _capture_thread(self, cap, frame_queue):
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
            if not frame_queue.full():
                frame_queue.put(frame)

    def _update_tracked_faces(self, detected_faces, frame):
        now = time.time()
        self.tracked_faces = [f for f in self.tracked_faces if now - f["last_seen"] < GONE_TIMEOUT]

        for (x, y, w, h) in detected_faces:
            rect = (x, y, w, h)
            matched = False

            for tracked in self.tracked_faces:
                if compute_iou(rect, tracked["rect"]) >= MATCH_IOU_THRESHOLD:
                    tracked["rect"] = rect
                    tracked["last_seen"] = now
                    if not tracked["notified"]:
                        tracked["frame_count"] += 1
                        if tracked["frame_count"] >= NOTIFICATION_FRAME_THRESHOLD:
                            tracked["notified"] = True
                            x1 = max(0, x - FACE_PADDING)
                            y1 = max(0, y - FACE_PADDING)
                            x2 = min(frame.shape[1], x + w + FACE_PADDING)
                            y2 = min(frame.shape[0], y + h + FACE_PADDING)
                            face_img = frame[y1:y2, x1:x2].copy()
                            self.notifications_queue.put({"x": x, "y": y, "w": w, "h": h, "image": face_img})
                    matched = True
                    break

            if not matched:
                self.tracked_faces.append({
                    "rect": rect,
                    "last_seen": now,
                    "frame_count": 1,
                    "notified": False,
                })

    def _process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10, minSize=(30, 30))
        self._update_tracked_faces(faces if len(faces) > 0 else [], frame)
        for tracked in self.tracked_faces:
            x, y, w, h = tracked["rect"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return frame

    def _notification_loop(self, stop_event):
        face_count = 0
        os.makedirs(SAVE_DIR, exist_ok=True)
        while not stop_event.is_set():
            try:
                notification = self.notifications_queue.get(timeout=0.1)
                img = notification.pop("image")
                filename = f"face_{face_count}_{int(time.time())}.jpg"
                filepath = os.path.join(SAVE_DIR, filename)
                cv2.imwrite(filepath, img)
                face_count += 1
                self._evict_old_images()
                print(f"New face detected: {notification}, saved to: {filepath}")
            except queue.Empty:
                continue

    def _evict_old_images(self):
        files = sorted(
            (f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")),
            key=lambda f: os.path.getmtime(os.path.join(SAVE_DIR, f))
        )
        for f in files[:-MAX_SAVED_IMAGES]:
            os.remove(os.path.join(SAVE_DIR, f))

    def _main_loop(self, stop_event):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("No camera found")
            self.running = False
            return

        frame_queue = queue.Queue(maxsize=2)
        capture_t = threading.Thread(target=self._capture_thread, args=(cap, frame_queue), daemon=True)
        capture_t.start()

        while not stop_event.is_set():
            if not frame_queue.empty():
                frame = frame_queue.get()
                self._process_frame(frame)

        cap.release()

    def start(self):
        if self.running:
            return False
        self.running = True
        self.tracked_faces = []
        stop_event = threading.Event()
        self._stop_event = stop_event

        notif_thread = threading.Thread(target=self._notification_loop, args=(stop_event,))
        main_thread = threading.Thread(target=self._main_loop, args=(stop_event,))

        notif_thread.start()
        main_thread.start()
        self._threads = [notif_thread, main_thread]
        return True

    def stop(self):
        if not self.running:
            return False
        self.running = False
        self._stop_event.set()
        for t in self._threads:
            t.join()
        self._threads = []
        return True