"""
Program that takes images from the Crazyflie AI deck and performs navigation using the LFM2-VL-3B model.

Author: Richard Beattie

The flow is the following:
1. Get task from the user (e.g., "throw away the trash")
2. Capture an image of the scene from the AI deck camera
3. Use LFM2-VL to find the object in the scene that best enables successful completion of the task
4. In a loop until the task is complete:
    a. Get the current image from the camera
    b. Perform super-resolution on the image using Spandrel
    c. Run object detection on the upscaled image using YOLO-World
    d. Navigate towards that object

Note future work would be:
1. Use a better camera to remove the super-resolution step
2. See about doing image localization directly with LFM2-VL instead of YOLO-WORLD
"""
import os

from src.get_object_descriptor import get_object_for_task
os.environ["YOLO_OFFLINE"] = "true"

import time
import json
import zmq
import cv2
from ultralytics import YOLO
from src import upscale_with_spandrel
import numpy as np

from streamer import CameraStreamer

# ---- ZMQ settings --------------------------------------------------------
DRONE_ID = 10
ZMQ_ADDRESS = "tcp://localhost:5558"

# ---- Navigation parameters -----------------------------------------------
# forward/lateral values are on the GUI spinbox scale: -2.0 … +2.0
# yaw values are on the GUI spinbox scale: -180.0 … +180.0
# The ×100 scaling to the drone is applied automatically by the receiver.
FORWARD_SPEED = 0.5         # spinbox units – slow but visible
YAW_RATE_GAIN = 10.0        # spinbox yaw units per unit of normalised error
LATERAL_GAIN = 0.3         # spinbox lateral units per unit of normalised error
CENTER_DEADZONE = 0.10      # normalised; no correction if error < this
CONF_THRESHOLD = 0.15       # ignore detections below this confidence
CLOSE_AREA_FRAC = 0.24     # stop when bbox area > this fraction of frame
ERROR_EMA_ALPHA = 0.4       # smoothing factor for error_x (0=frozen, 1=raw)
COAST_FRAMES = 10           # frames to keep last command when detection is lost

def get_task() -> str:
    task = input("What task would you like the robot to perform? ")
    return task.strip()

def best_detection(results):
    """Return (xyxy, conf) of the highest-confidence detection, or None."""
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    confs = boxes.conf.cpu().numpy()
    best_idx = confs.argmax()
    if confs[best_idx] < CONF_THRESHOLD:
        return None
    xyxy = boxes.xyxy[best_idx].cpu().numpy()  # [x1, y1, x2, y2]
    return xyxy, float(confs[best_idx])


def send_command(socket, *, forward=None, lateral=None, yaw=None):
    """Push a JSON velocity command to the drone via ZMQ."""
    msg = {"droneId": DRONE_ID}
    if forward is not None:
        msg["forward"] = float(forward)
    if lateral is not None:
        msg["lateral"] = float(lateral)
    if yaw is not None:
        msg["yaw"] = float(yaw)
    socket.send_string(json.dumps(msg))


def navigate_to_target(obj_desc=None):
    """Detect the target, centre it, and fly towards it via ZMQ commands."""

    # -- Set up ZMQ push socket --------------------------------------------
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.connect(ZMQ_ADDRESS)
    print(f"ZMQ PUSH socket connected to {ZMQ_ADDRESS}")

    model = YOLO("yolov8x-worldv2.pt")
    model.set_classes([obj_desc])

    streamer = CameraStreamer()
    streamer.start()

    print("Starting navigation loop")
    smoothed_error_x: float | None = None  # EMA state
    last_forward = 0.0
    last_lateral = 0.0
    last_yaw = 0.0
    coast_remaining = 0
    
    # FPS tracking
    frame_count = 0
    last_print_time = time.time()

    try:
        while True:
            frame = streamer.get_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            frame_count += 1
            current_time = time.time()
            elapsed = current_time - last_print_time
            
            # Print FPS every second
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                print(f"FPS: {fps:.1f}")
                frame_count = 0
                last_print_time = current_time

            h, w = frame.shape[:2]
            frame_cx = w / 2.0

            # --- Detect ---
            results = model.predict(frame, verbose=False)
            det = best_detection(results)

            annotated = results[0].plot()
            cv2.imshow("Camera Stream", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User requested quit")
                break

            if det is None:
                if coast_remaining > 0:
                    # Keep last forward/lateral but zero yaw while coasting
                    coast_remaining -= 1
                    print(f"Detection lost – coasting ({coast_remaining} frames left)")
                    send_command(sock, forward=last_forward, lateral=last_lateral, yaw=0.0)
                else:
                    send_command(sock, forward=0.0, lateral=0.0, yaw=0.0)
                time.sleep(0.1)
                continue

            xyxy, conf = det
            x1, y1, x2, y2 = xyxy
            bbox_cx = (x1 + x2) / 2.0
            bbox_w = x2 - x1
            bbox_h = y2 - y1
            bbox_area_frac = (bbox_w * bbox_h) / (w * h)

            print("xyxy:", xyxy, "frame size:", (w, h))

            # Normalised horizontal error: -1 (target left) … +1 (right)
            raw_error_x = (bbox_cx - frame_cx) / frame_cx
            if smoothed_error_x is None:
                smoothed_error_x = raw_error_x
            else:
                smoothed_error_x = ERROR_EMA_ALPHA * raw_error_x + (1 - ERROR_EMA_ALPHA) * smoothed_error_x
            error_x = smoothed_error_x
            coast_remaining = COAST_FRAMES  # reset coast budget on successful detection

            print(
                f"conf={conf:.2f}  cx_err={error_x:+.2f} (raw {raw_error_x:+.2f})  "
                f"area={bbox_area_frac:.3f}"
            )

            # --- Check if we're close enough ------------------------------
            print(f"Box area frac: {bbox_area_frac:.3f} (threshold {CLOSE_AREA_FRAC})")
            if bbox_area_frac > CLOSE_AREA_FRAC:
                print("Target is close – stopping.")
                send_command(sock, forward=0.0, lateral=0.0, yaw=0.0)
                break

            # --- Compute velocity commands --------------------------------
            if abs(error_x) > CENTER_DEADZONE:
                yaw_rate = -YAW_RATE_GAIN * error_x
                lateral = -LATERAL_GAIN * error_x
            else:
                yaw_rate = 0.0
                lateral = 0.0

            # Move forward slowly when roughly centred
            forward = FORWARD_SPEED if abs(error_x) < CENTER_DEADZONE * 2 else 0.0

            last_forward, last_lateral, last_yaw = forward, lateral, yaw_rate
            send_command(sock, forward=forward, lateral=lateral, yaw=yaw_rate)
            time.sleep(0.05)

    finally:
        send_command(sock, forward=0.0, lateral=0.0, yaw=0.0)
        print("Sent stop command.")
        sock.close()
        ctx.term()

    streamer.stop()
    cv2.destroyAllWindows()
    print("Done")

if __name__ == '__main__':
    task = get_task()

    # -- Set up camera stream & YOLO model (once) --------------------------
    streamer = CameraStreamer()
    streamer.start()

    # Wait for a frame
    while True:
        frame = streamer.get_frame()
        if frame is not None:
            break
        time.sleep(0.05)

    streamer.stop()
    
    # Use that frame to get the target descriptor

    print("Getting object descriptor")

    obj_desc = get_object_for_task(task, frame)

    print(obj_desc)

    navigate_to_target(obj_desc=obj_desc)