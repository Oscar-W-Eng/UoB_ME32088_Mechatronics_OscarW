"""
This script probes supported camera resolutions, then displays live color and grayscale frames.

@author: ioannisgeorgilas
"""

# This is the vision library OpenCV
import cv2
import logging
# This is a library for mathematical functions for python (used later)
import numpy as np
# This is a library to get access to time-related functionalities
import time

logging.basicConfig(level=logging.INFO)

def probe_resolutions(cap, candidates=None, wait=0.1):
    """Try setting each candidate resolution and read back what the camera accepted."""
    if candidates is None:
        candidates = [
            (1920,1080),(1600,1200),(1280,1024),(1280,960),
            (1280,720),(1024,768),(800,600),(640,480),
            (640,360),(320,240)
        ]
    supported = []
    for w,h in candidates:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        time.sleep(wait)  # give camera/driver a moment
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if actual_w == w and actual_h == h:
            supported.append((w,h))
        else:
            # some cameras report scaled/nearest size; treat equals as support
            # you can include near matches if desired
            pass
    return supported

# Select the first camera (0) that is connected to the machine
# in Laptops should be the built-in camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    logging.error("Could not open camera 0")
    raise SystemExit(1)
logging.info("Camera 0 opened")

# Probe before forcing other settings
# logging.info("Probing common camera resolutions")
# supported = probe_resolutions(cap)
# logging.info("Supported resolutions (exact matches): %s", supported)

# Set the width and height of the camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
logging.info(
    "Camera resolution: %dx%d",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
)

#Create two opencv named windows
cv2.namedWindow("frame-image", cv2.WINDOW_AUTOSIZE)
cv2.namedWindow("y_channel-image", cv2.WINDOW_AUTOSIZE)
cv2.namedWindow("u_channel-image", cv2.WINDOW_AUTOSIZE)
cv2.namedWindow("v_channel-image", cv2.WINDOW_AUTOSIZE)

cv2.namedWindow("thressholded-v-channel-image", cv2.WINDOW_AUTOSIZE)

#Position the windows next to each other
cv2.moveWindow("frame-image",0,100)
cv2.moveWindow("y_channel-image",640,100)

# Execute this continuously
last_fps_log = time.perf_counter()
while(True):
    
    # Start the performance clock
    start = time.perf_counter()
    
    # Capture current frame from the camera
    ret, frame = cap.read()
    if not ret:
        logging.error("Could not read a frame from camera 0")
        break
    
    # Convert the image to YUV and split it into its individual channels
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    y_channel, u_channel, v_channel = cv2.split(yuv)

    # Display the original frame in a window
    cv2.imshow('frame-image',frame)

    cv2.imshow('y_channel-image',y_channel)
    cv2.imshow('u_channel-image',u_channel)
    cv2.imshow('v_channel-image',v_channel)

    threshold_value = 180
    _, thresholded_v_channel = cv2.threshold(v_channel, threshold_value, 255, cv2.THRESH_BINARY)
    cv2.imshow('thressholded-v-channel-image', thresholded_v_channel)

    # Display the grey image in another window
    # cv2.imshow('gray-image',gray)
    
    # Stop the performance counter
    end = time.perf_counter()
    
    # Report the frame rate once per second rather than on every frame
    if end - last_fps_log >= 1.0:
        logging.info("Camera FPS: %.1f", 1 / (end - start))
        last_fps_log = end

    # If the button q is pressed in one of the windows 
    if cv2.waitKey(20) & 0xFF == ord('q'):
        # Exit the While loop
        break
    

# When everything done, release the capture
cap.release()
# close all windows
cv2.destroyAllWindows()
logging.info("Camera capture stopped")
# exit the kernel
exit(0)