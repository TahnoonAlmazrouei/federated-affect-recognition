"""Share the Windows webcam with Ubuntu (WSL) as a local video stream.

WSL cannot open the laptop camera directly, so Windows reads the camera here and
Ubuntu reads it over the laptop's internal network link. No model runs here,
nothing is saved, and nothing leaves the laptop.

    py cam_share.py            # built-in camera, port 8081
    py cam_share.py --camera 1 # USB camera (e.g. Logitech C270)
Stop with Ctrl+C.
"""
import argparse
import http.server
import threading
import time

import cv2

p = argparse.ArgumentParser()
p.add_argument("--camera", type=int, default=0)
p.add_argument("--port", type=int, default=8081)
args = p.parse_args()

cam = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else None
if cam is None or not cam.isOpened():
    cam = cv2.VideoCapture(args.camera)
if not cam.isOpened():
    raise SystemExit("Could not open the camera. Try --camera 1.")
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

latest, cond, running = None, threading.Condition(), True


def grab():
    global latest
    while running:
        ok, frame = cam.read()
        if not ok:
            time.sleep(0.01)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with cond:
                latest = buf.tobytes()
                cond.notify_all()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while running:
                with cond:
                    cond.wait(timeout=1.0)
                    jpg = latest
                if jpg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


threading.Thread(target=grab, daemon=True).start()
server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
server.daemon_threads = True
print(f"Camera {args.camera} shared on port {args.port}. Leave this window open.")
print("Press Ctrl+C to stop.")
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    running = False
    cam.release()
    print("Stopped. Camera released.")
