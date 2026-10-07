import os
import cv2

# Force RTSP to use TCP to avoid UDP packet loss and HEVC (H.265) POC errors
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

WINDOW_NAME = "Smart Campus Surveillance"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

rtsp_url = "rtsp://192.168.29.53:5543/a66abb5684c45962d887564f08346e8d/live/channel0"

cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Failed to open stream.")
    exit()

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

failed_reads = 0

while True:
    ret, frame = cap.read()

    if not ret:
        failed_reads += 1
        print("Frame dropped...")
        if failed_reads >= 10:
            print("10 consecutive failed reads. Reconnecting...")
            cap.release()
            import time
            time.sleep(1)
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            failed_reads = 0
        continue

    failed_reads = 0
    display = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))

    cv2.imshow(WINDOW_NAME, display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
