# Object-detection-using-web-camera

### Name: KANNADHASAN J
### Register No.: 212224240071

## Aim

To perform real-time object detection using a trained YOLO model through a laptop webcam and display the detected objects with their bounding boxes and confidence scores.

## Algorithm

### Import Libraries
Import the required libraries such as Ultralytics YOLO, OpenCV, Matplotlib, and time-related modules.
### Load the YOLO Model
Load the pre-trained YOLO model using the YOLO() function.
### Initialize the Webcam
Open the laptop camera using cv2.VideoCapture(0) and check whether the camera is available.
### Capture Video Frames
Continuously capture individual frames from the webcam using cap.read().
### Perform Object Detection
Pass each captured frame to the YOLO model with a specified confidence threshold to identify objects.
### Draw Detection Results
Generate an annotated frame containing bounding boxes, object names, and confidence scores using the YOLO plot() function.
### Display and Control Execution
Convert the frame from BGR to RGB and display it using Matplotlib. Continue detection until the specified time limit is reached.
### Release Resources
Stop the detection process, release the webcam using cap.release(), and close OpenCV windows.

## Program
```
from ultralytics import YOLO
import cv2
import time
import matplotlib.pyplot as plt

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened")
else:
    print("Scanning started for 15 seconds...")

start_time = time.time()
final_image = None

while time.time() - start_time < 15:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # YOLO detection
    results = model(
        frame,
        conf=0.60,
        verbose=False
    )

    # Draw detection boxes
    output = results[0].plot()

    # Keep latest frame
    final_image = output.copy()

    # Show camera
    cv2.imshow("Scanning - Press Q to stop", output)

    # Stop manually
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Stop camera
cap.release()
cv2.destroyAllWindows()

# -----------------------------------
# SAVE FINAL OUTPUT
# -----------------------------------

if final_image is not None:

    output_path = "output.jpg"

    cv2.imwrite(output_path, final_image)

    print("Scanning completed.")
    print("Output image saved as:", output_path)

    # Display saved image in Jupyter
    image = cv2.imread(output_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    plt.axis("off")
    plt.title("Final Detection Output")
    plt.show()

else:
    print("No image was captured.")

from IPython.display import display
from PIL import Image

display(Image.open("output.jpg"))
```

## Output

<img width="640" height="480" alt="download" src="https://github.com/user-attachments/assets/7aa658fb-c735-4e4d-b435-5cad827b4919" />


## Result

Thus, real-time object detection was successfully performed using a trained YOLO model and a laptop webcam, with detected objects displayed along with their bounding boxes and confidence scores.
