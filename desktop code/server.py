import socket
import struct
import os
import json
from datetime import datetime

from inference_sdk import InferenceHTTPClient


# ============================================================
# ROBOFLOW SETUP
# ============================================================

client = InferenceHTTPClient(
    api_url="http://localhost:9001",
    api_key="23mxqqVRlroFD9gSLOtz"
)

WORKSPACE_NAME = "eriks-workspace-5w8fh"

WORKFLOW_ID = (
    "bird-classification-vbird-classification-"
    "bhpcw-2-rfdetr-small-t1-logic"
)


# ============================================================
# IMAGE SERVER SETUP
# ============================================================

HOST = "0.0.0.0"
PORT = 5000

SAVE_FOLDER = "received_images"

# Create folder automatically if it doesn't exist
os.makedirs(SAVE_FOLDER, exist_ok=True)


# Create TCP server
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

server.bind((HOST, PORT))

server.listen(5)

print("===================================")
print(" Raspberry Pi Image Server")
print("===================================")
print(f"Listening on port {PORT}")
print("Waiting for Raspberry Pi...\n")


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # Wait for Raspberry Pi
    conn, addr = server.accept()

    print(f"Connected from {addr}")


    # --------------------------------------------------------
    # RECEIVE IMAGE SIZE
    # --------------------------------------------------------

    size_data = b""

    while len(size_data) < 8:

        packet = conn.recv(8 - len(size_data))

        if not packet:
            break

        size_data += packet


    # Make sure we received the full size header
    if len(size_data) != 8:

        print("Failed to receive image size.")

        conn.close()

        continue


    image_size = struct.unpack(">Q", size_data)[0]

    print(f"Incoming image size: {image_size} bytes")


    # --------------------------------------------------------
    # RECEIVE IMAGE
    # --------------------------------------------------------

    image_data = b""

    while len(image_data) < image_size:

        packet = conn.recv(
            min(4096, image_size - len(image_data))
        )

        if not packet:
            break

        image_data += packet


    conn.close()


    # Make sure entire image arrived
    if len(image_data) != image_size:

        print("Image transfer incomplete.")

        continue


    # --------------------------------------------------------
    # SAVE IMAGE
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S-%f"
    )

    filename = f"{timestamp}.jpg"

    filepath = os.path.join(
        SAVE_FOLDER,
        filename
    )


    with open(filepath, "wb") as f:

        f.write(image_data)


    print(f"Saved image: {filepath}")


    # ========================================================
    # RUN ROBOFLOW WORKFLOW
    # ========================================================

    try:

        print("Running Roboflow inference...")


        result = client.run_workflow(

            workspace_name=WORKSPACE_NAME,

            workflow_id=WORKFLOW_ID,

            images={
                "image": filepath
            },

            use_cache=False
        )


        # ----------------------------------------------------
        # SAVE FULL PREDICTION
        # ----------------------------------------------------

        prediction_file = os.path.join(
            SAVE_FOLDER,
            f"{timestamp}_prediction.json"
        )


        with open(
            prediction_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                result,
                f,
                indent=4
            )


        print(
            f"Saved prediction: {prediction_file}"
        )


        # ----------------------------------------------------
        # READ USEFUL RESULTS
        # ----------------------------------------------------

        data = result[0]

        bird_count = data.get(
            "bird_count",
            0
        )

        predictions = data.get(
            "predictions",
            []
        )


        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print("\n==============================")
        print("       ROBOFLOW RESULT")
        print("==============================")

        print(
            f"Bird count: {bird_count}"
        )

        print(
            f"Predictions: {len(predictions)}"
        )

        print("==============================\n")


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except Exception as e:

        print("\n!!! ROBOFLOW ERROR !!!")

        print(e)

        print()