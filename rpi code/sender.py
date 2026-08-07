import socket
import struct
import time
from pathlib import Path

from picamera2 import Picamera2


# Change this to your Windows computer's IPv4 address
WINDOWS_IP = "192.168.1.100"
PORT = 5000

CAPTURE_PATH = Path("captured_image.jpg")
LABELED_PATH = Path("labeled_image.jpg")


def receive_exactly(connection, byte_count):
    """Receive exactly byte_count bytes or return None."""
    data = b""

    while len(data) < byte_count:
        packet = connection.recv(byte_count - len(data))

        if not packet:
            return None

        data += packet

    return data


# ============================================================
# CAMERA SETUP
# ============================================================

camera = Picamera2()

camera.configure(
    camera.create_still_configuration(
        main={
            "size": (1280, 720)
        }
    )
)

camera.start()

# Allow exposure and white balance to adjust
time.sleep(2)


try:
    # Capture JPEG directly
    camera.capture_file(str(CAPTURE_PATH))

    with open(CAPTURE_PATH, "rb") as file:
        image_data = file.read()

    print(f"Captured image: {CAPTURE_PATH}")
    print(f"Image size: {len(image_data)} bytes")

    # Connect to Windows
    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as client:

        client.settimeout(120)

        print(f"Connecting to {WINDOWS_IP}:{PORT}...")

        client.connect((WINDOWS_IP, PORT))

        # Send original-image size
        client.sendall(
            struct.pack(">Q", len(image_data))
        )

        # Send original image
        client.sendall(image_data)

        print("Image sent. Waiting for labeled image...")

        # Receive labeled-image size
        size_data = receive_exactly(client, 8)

        if size_data is None:
            raise RuntimeError(
                "Windows disconnected before sending a response."
            )

        labeled_size = struct.unpack(">Q", size_data)[0]

        if labeled_size == 0:
            raise RuntimeError(
                "Windows reported that inference failed."
            )

        # Receive labeled image
        labeled_data = receive_exactly(
            client,
            labeled_size
        )

        if labeled_data is None:
            raise RuntimeError(
                "The labeled-image transfer was incomplete."
            )

        # Save labeled image on Pi
        with open(LABELED_PATH, "wb") as file:
            file.write(labeled_data)

        print(f"Labeled image saved as: {LABELED_PATH}")

finally:
    camera.stop()