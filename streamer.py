import socket
import struct
import threading
import time

import cv2
import numpy as np


class CameraStreamer:
    """Receives JPEG frames from an ESP32 camera over UDP.

    Usage::

        streamer = CameraStreamer()
        streamer.start()

        frame = streamer.get_frame()       # latest frame (numpy BGR) or None
        frame = streamer.get_frame(addr)    # frame from a specific source

        streamer.stop()
    """

    CPX_HEADER_SIZE = 4   # 2 bytes length + 1 byte dst + 1 byte src
    IMG_HEADER_MAGIC = 0xBC
    IMG_HEADER_SIZE = 11  # Magic + Width + Height + Depth + Type + Size

    MAGIC_BYTE = b'FER'

    def __init__(
        self,
        udp_ip: str = "0.0.0.0",
        udp_port: int = 5001,
        esp32_ip: str = "192.168.4.1",
        esp32_port: int = 5000,
        max_streams: int = 3,
    ):
        self.udp_ip = udp_ip
        self.udp_port = udp_port
        self.esp32_ip = esp32_ip
        self.esp32_port = esp32_port
        self.max_streams = max_streams

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._streams: dict = {}
        self._latest_frames: dict = {}  # addr -> numpy BGR image
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    # ---- public API --------------------------------------------------------

    def start(self) -> None:
        """Bind the socket, send the magic byte, and start the receiver thread."""
        self._sock.bind((self.udp_ip, self.udp_port))
        print(f"Listening for UDP packets on port {self.udp_port}...")

        print(f"Sending magic byte to ESP32 at {self.esp32_ip}:{self.esp32_port}")
        self._sock.sendto(self.MAGIC_BYTE, (self.esp32_ip, self.esp32_port))

        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the receiver thread and close the socket."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sock.close()

    def get_frame(self, addr=None) -> np.ndarray | None:
        """Return the most recent decoded frame (BGR numpy array).

        Parameters
        ----------
        addr : tuple, optional
            ``(ip, port)`` of the stream.  If *None*, returns the latest frame
            from any source.
        """
        with self._lock:
            if addr is not None:
                return self._latest_frames.get(addr)
            # Return the most-recently updated frame across all sources.
            if self._latest_frames:
                return next(reversed(self._latest_frames.values()))
            return None

    # ---- internals ---------------------------------------------------------

    def _receive_loop(self) -> None:
        while self._running:
            try:
                data, addr = self._sock.recvfrom(2048)
            except OSError:
                break

            if addr not in self._streams:
                if len(self._streams) >= self.max_streams:
                    continue
                self._streams[addr] = {
                    'buffer': bytearray(),
                    'expected_size': None,
                    'receiving': False,
                    'packet_count': 0,
                    'last_frame_time': None,
                }
                # print(f"New stream from {addr[0]}:{addr[1]}")

            stream = self._streams[addr]

            # Check for image header
            if (
                len(data) >= self.CPX_HEADER_SIZE + 1
                and data[self.CPX_HEADER_SIZE] == self.IMG_HEADER_MAGIC
            ):
                payload = data[self.CPX_HEADER_SIZE:]
                if len(payload) < self.IMG_HEADER_SIZE:
                    continue

                _, width, height, depth, fmt, size = struct.unpack(
                    '<BHHBBI', payload[: self.IMG_HEADER_SIZE]
                )
                stream['expected_size'] = size
                stream['buffer'] = bytearray(payload[self.IMG_HEADER_SIZE:])
                stream['receiving'] = True
                stream['packet_count'] = 1

            elif stream['receiving']:
                stream['buffer'].extend(data[self.CPX_HEADER_SIZE:])
                stream['packet_count'] += 1

                if (
                    stream['expected_size'] is not None
                    and len(stream['buffer']) >= stream['expected_size']
                ):
                    now = time.time()
                    if stream['last_frame_time'] is not None:
                        delta = now - stream['last_frame_time']
                        fps = 1.0 / delta if delta > 0 else 0.0
                        # print(
                        #     f"[{addr}] delta: {delta:.3f}s  FPS: {fps:.2f}"
                        # )
                    stream['last_frame_time'] = now

                    try:
                        np_data = np.frombuffer(stream['buffer'], np.uint8)
                        decoded = cv2.imdecode(np_data, cv2.IMREAD_COLOR)
                        if decoded is not None:
                            with self._lock:
                                self._latest_frames[addr] = decoded
                        else:
                            print(f"[{addr}] Failed to decode image")
                    except Exception as e:
                        print(f"[{addr}] Decode error: {e}")

                    stream['receiving'] = False
                    stream['expected_size'] = None


# ---------------------------------------------------------------------------
# Standalone usage: stream & display with OpenCV
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    streamer = CameraStreamer()
    streamer.start()

    try:
        while True:
            frame = streamer.get_frame()
            if frame is not None:
                cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        streamer.stop()
        cv2.destroyAllWindows()
        streamer['packet_count'] = 0
