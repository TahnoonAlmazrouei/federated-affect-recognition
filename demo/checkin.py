"""Affect-aware component: a consent-gated expression check-in that runs fully on this device.
Works the same on the laptop and on the Jetson; it only needs onnxruntime, OpenCV and numpy.

    python demo/checkin.py --onnx deploy/dinov2_s_fedavg_a0.5_E5_s0.onnx
    python demo/checkin.py --onnx deploy/<name>.onnx --benchmark 200   # speed test, no camera
    python demo/checkin.py --onnx deploy/<name>.onnx --images data/test --delay 1500
        # photo mode: held-out FER2013 test faces, true label vs the model's answer

What it does and does not do:
  - asks for consent before the camera opens
  - finds a face (no identity recognition), runs the federated model on the crop
  - shows "Possible expression: <label> (<confidence>)" or "Not sure"
  - shows frames per second and whether the device is online: unplug the network to show
    that nothing depends on it
  - saves nothing and sends nothing; press Q to quit
"""
import argparse
import json
import os
import platform
import socket
import threading
import time

import cv2
import numpy as np


def _add_nvidia_dll_dirs():
    """Windows: let ONNX Runtime find the CUDA/cuDNN DLLs that pip put under site-packages/nvidia."""
    if os.name != "nt":
        return
    import glob
    import site
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for root in roots:
        dirs = {os.path.dirname(f) for f in
                glob.glob(os.path.join(root, "nvidia", "**", "*.dll"), recursive=True)}
        for d in sorted(dirs):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dll_dirs()
import onnxruntime as ort  # noqa: E402

WHERE = "the Jetson" if platform.machine() in ("aarch64", "arm64") else "the laptop"

CONSENT = """
------------------------------------------------------------
 Expression check-in (course demo)
 - The camera image is processed on this device only.
 - No image, video or result is saved or sent anywhere.
 - The model estimates a facial EXPRESSION. It cannot know
   what you feel, and it will often be wrong or "not sure".
 - You can stop at any time by pressing Q.
------------------------------------------------------------
Type 'yes' to start the camera, anything else to cancel: """

WHITE, GREY, BLUE, GREEN, ORANGE = (255, 255, 255), (137, 135, 129), (214, 120, 42), (122, 175, 27), (52, 104, 235)


class NetworkWatch:
    """Checks every 3 s whether the internet is reachable, without slowing the video."""

    def __init__(self):
        self.online = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                socket.create_connection(("1.1.1.1", 53), timeout=1.5).close()
                self.online = True
            except OSError:
                self.online = False
            time.sleep(3)


def load_detector():
    """OpenCV's bundled frontal-face detector. Returns None if this OpenCV build lacks it."""
    try:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        det = cv2.CascadeClassifier(path) if os.path.exists(path) else None
        if det is not None and not det.empty():
            return det
    except Exception:
        pass
    print("Face detector not available in this OpenCV build (use opencv-python 4.x).\n"
          "Falling back to a fixed box: keep your face inside the square.")
    return None


def find_faces(detector, gray):
    if detector is not None:
        return detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(90, 90))
    h, w = gray.shape
    side = int(min(h, w) * 0.55)  # fallback: a centred square the user lines up with
    return [((w - side) // 2, (h - side) // 2, side, side)]


def crop_face(gray, box, margin=0.10):
    x, y, w, h = box
    m = int(margin * w)
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, gray.shape[1]), min(y + h + m, gray.shape[0])
    face = cv2.resize(gray[y0:y1, x0:x1], (48, 48), interpolation=cv2.INTER_AREA)
    return (face.astype(np.float32) / 255.0).reshape(1, 1, 48, 48)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def run_images(sess, classes, temp, tau, folder, delay, limit, no_window):
    """Photo mode: show held-out faces (folder/<emotion>/*.jpg), the true emotion and the
    model's answer, with a running score. No camera, so no consent prompt is needed."""
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    paths = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs
             if f.lower().endswith(exts)]
    if not paths:
        return print(f"No images found in {folder}")
    rng = np.random.default_rng(0)
    rng.shuffle(paths)
    paths = paths[:limit]
    seen = answered = correct = 0
    for p in paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        x = (cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
             / 255.0).reshape(1, 1, 48, 48)
        probs = softmax(sess.run(None, {"face": x})[0][0] / temp)
        k = int(np.argmax(probs))
        sure = probs[k] >= tau
        truth = os.path.basename(os.path.dirname(p)).lower()
        known = truth in classes
        seen += 1
        if sure:
            answered += 1
            correct += int(known and classes[k] == truth)
        if not sure:
            verdict, color = "Not sure", GREY
        elif not known:
            verdict, color = f"{classes[k]} ({probs[k]:.0%})", BLUE
        elif classes[k] == truth:
            verdict, color = f"{classes[k]} ({probs[k]:.0%})  correct", GREEN
        else:
            verdict, color = f"{classes[k]} ({probs[k]:.0%})  wrong", ORANGE
        score = (f"Answered {answered}/{seen} | correct {correct}/{answered}"
                 + (f" ({correct / answered:.0%})" if answered else ""))
        if no_window:
            print(f"true {truth:9s} | model {verdict:30s} | {score}")
            continue
        big = cv2.cvtColor(cv2.resize(gray, (384, 384), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_GRAY2BGR)
        canvas = np.full((384, 384 + 330, 3), 20, dtype=np.uint8)
        canvas[:, :384] = big
        x0 = 400
        cv2.putText(canvas, "Held-out test face", (x0, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1)
        cv2.putText(canvas, f"True: {truth if known else '?'}", (x0, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        cv2.putText(canvas, f"Model: {verdict}", (x0, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        for i, c in enumerate(classes):
            y0 = 150 + 24 * i
            cv2.putText(canvas, c, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.rectangle(canvas, (x0 + 80, y0 - 11), (x0 + 80 + int(200 * probs[i]), y0), color, -1)
        cv2.putText(canvas, score, (x0, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        cv2.putText(canvas, "Any key: next | Q: quit", (x0, 365), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, GREY, 1)
        cv2.imshow("Expression check-in: photo mode", canvas)
        if cv2.waitKey(delay if delay > 0 else 0) & 0xFF in (ord("q"), ord("Q")):
            break
    print(f"Photo mode finished. {score}")
    if not no_window:
        cv2.destroyAllWindows()


def make_session(path, cpu_only=False):
    if not cpu_only and hasattr(ort, "preload_dlls"):
        try:   # load the CUDA/cuDNN libraries that pip installed with onnxruntime-gpu[cuda,cudnn]
            ort.preload_dlls()
        except Exception as e:
            print("Could not preload CUDA libraries:", e)
    wanted = ["CPUExecutionProvider"] if cpu_only else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    providers = [p for p in wanted if p in ort.get_available_providers()]
    sess = ort.InferenceSession(path, providers=providers)
    return sess, sess.get_providers()[0].replace("ExecutionProvider", "")



class Streamer:
    """Serves the annotated video as an MJPEG stream, so a browser on another computer
    (e.g. the laptop connected to a headless Jetson) can watch it. Nothing is stored."""

    PAGE = (b"<!doctype html><html><head><title>Expression check-in (" + WHERE.split()[-1].encode() + b")</title>"
            b"<style>body{margin:0;background:#111;color:#eee;font:16px sans-serif;text-align:center}"
            b"img{max-width:100%;height:auto;margin-top:12px}</style></head><body>"
            b"<div style='padding:10px'>Expression check-in: computed on " + WHERE.encode() + b"</div>"
            b"<img src='/stream'></body></html>")

    def __init__(self, port):
        import http.server
        self.jpg, self.cond, self.running = None, threading.Condition(), True
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while outer.running:
                            with outer.cond:
                                outer.cond.wait(timeout=1.0)
                                jpg = outer.jpg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(outer.PAGE)

        self.server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        ips = os.popen("hostname -I 2>/dev/null").read().split()
        ips = [i for i in ips if ":" not in i and not i.startswith("172.17.")] + ["localhost"]
        print("\nOpen one of these in a browser on the laptop:")
        for ip in ips:
            print(f"   http://{ip}:{port}")
        print("Press Ctrl+C here to stop.\n")

    def publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                self.cond.notify_all()

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        self.server.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, help="a .onnx file from fedfer.export_onnx")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", default=None, help="read a video file instead of the camera")
    p.add_argument("--smooth", type=float, default=0.25, help="0-1, lower = steadier output")
    p.add_argument("--benchmark", type=int, default=0, help="time N predictions and exit")
    p.add_argument("--images", default=None,
                   help="photo mode: a folder of faces, e.g. data/test (no camera)")
    p.add_argument("--delay", type=int, default=0,
                   help="photo mode: ms per photo (0 = wait for a key press)")
    p.add_argument("--limit", type=int, default=200, help="photo mode: how many photos")
    p.add_argument("--margin", type=float, default=0.10,
                   help="extra space around the detected face (FER2013 crops are fairly tight)")
    p.add_argument("--no-window", action="store_true", help="print results instead of showing video")
    p.add_argument("--cpu", action="store_true", help="force the CPU even if a GPU is available")
    p.add_argument("--hide-face", action="store_true", help="pixelate the face in the window (model still sees it)")
    p.add_argument("--save-dir", default=None, help="press S to save the (face-hidden) window here")
    p.add_argument("--serve", type=int, default=0, metavar="PORT",
                   help="show the video in a web browser on another computer (e.g. 8080) instead of a window")
    p.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    with open(os.path.splitext(args.onnx)[0] + ".json") as f:
        info = json.load(f)
    classes, temp, tau = info["classes"], info["temperature"], info["tau"]
    sess, device = make_session(args.onnx, args.cpu)

    if args.benchmark:
        x = np.random.rand(1, 1, 48, 48).astype(np.float32)
        for _ in range(5):
            sess.run(None, {"face": x})
        t0 = time.time()
        for _ in range(args.benchmark):
            sess.run(None, {"face": x})
        ms = (time.time() - t0) / args.benchmark * 1000
        return print(f"{info['name']} on {device}: {ms:.1f} ms per face ({1000 / ms:.0f} faces/s)")

    if args.images:
        return run_images(sess, classes, temp, tau, args.images, args.delay, args.limit,
                          args.no_window)

    consent = CONSENT
    if args.serve:
        consent = consent.replace(" - No image, video or result is saved or sent anywhere.",
                                  " - The video is shown on your connected laptop over the local link only.\n"
                                  " - No image, video or result is saved.")
    if not args.yes and input(consent).strip().lower() != "yes":
        return print("Cancelled. The camera was not opened.")

    if args.save_dir:
        args.hide_face = True   # screenshots never show a face
        os.makedirs(args.save_dir, exist_ok=True)
    shots = 0
    detector, net = load_detector(), NetworkWatch()
    cam = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cam.isOpened():
        return print("Could not open the camera. Try --camera 1.")
    probs, fps, t_last, frames = None, 0.0, time.time(), 0
    stream = Streamer(args.serve) if args.serve else None
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            if not args.video or args.video.startswith("http"):
                frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = find_faces(detector, gray)
            text = "No face found"
            if len(faces):
                box = max(faces, key=lambda b: b[2] * b[3])  # largest face only
                t0 = time.time()
                logits = sess.run(None, {"face": crop_face(gray, box, args.margin)})[0][0]
                infer_ms = (time.time() - t0) * 1000
                p_now = softmax(logits / temp)
                probs = p_now if probs is None else (1 - args.smooth) * probs + args.smooth * p_now
                k = int(np.argmax(probs))
                sure = probs[k] >= tau
                text = f"Possible expression: {classes[k]} ({probs[k]:.0%})" if sure else "Not sure"
                color = BLUE if sure else GREY
                x, y, w, h = box
                if args.hide_face:   # display only: the model already ran on the real crop
                    px, py = int(w * 0.25), int(h * 0.25)
                    x0, y0b = max(x - px, 0), max(y - py, 0)
                    x1, y1 = min(x + w + px, frame.shape[1]), min(y + h + py, frame.shape[0])
                    region = frame[y0b:y1, x0:x1]
                    small = cv2.resize(region, (6, 6), interpolation=cv2.INTER_AREA)
                    frame[y0b:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0b), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, text, (x, max(y - 12, 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                for i, c in enumerate(classes):  # one bar per class, so uncertainty stays visible
                    y0 = 40 + 22 * i
                    cv2.putText(frame, c, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
                    cv2.rectangle(frame, (90, y0 - 11), (90 + int(120 * probs[i]), y0), color, -1)
            else:
                probs = None
            frames += 1
            if time.time() - t_last >= 1.0:
                fps, frames, t_last = frames / (time.time() - t_last), 0, time.time()
                if args.no_window:
                    print(f"{fps:4.1f} FPS | {text}")
            status = {True: ("online", WHITE), False: ("OFFLINE - still running locally", GREEN),
                      None: ("checking...", GREY)}[net.online]
            h_img = frame.shape[0]
            cv2.putText(frame, f"{fps:.1f} FPS on {device}" + (f" | model {infer_ms:.0f} ms" if len(faces) else ""),
                        (10, h_img - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
            cv2.putText(frame, f"Network: {status[0]}", (10, h_img - 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, status[1], 1)
            cv2.putText(frame, (f"Computed on {WHERE}. Nothing is saved. Ctrl+C to stop." if stream else
                                "Face hidden. S: save screenshot. Q: quit." if args.save_dir else
                                "Runs on this device. Nothing is saved. Press Q to quit."),
                        (10, h_img - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
            if stream:
                stream.publish(frame)
            if args.no_window or stream:
                if stream and frames == 0:
                    print(f"{fps:4.1f} FPS on {device} | {text}")
                continue
            cv2.imshow("Expression check-in (federated model)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if args.save_dir and key in (ord("s"), ord("S")):
                shots += 1
                name = classes[int(np.argmax(probs))] if probs is not None else "noface"
                path = os.path.join(args.save_dir, f"checkin_{shots:02d}_{name}.png")
                cv2.imwrite(path, frame)
                print("saved", path)
    except KeyboardInterrupt:
        print("\nStopped.")
    cam.release()
    if stream:
        stream.stop()
    elif not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
