"""
IP Camera Discovery & RTSP Stream Analyzer
Tests ONVIF services, extracts all media stream profiles, and validates RTSP frame capture.
"""

import os
import socket
import time
import cv2
from onvif import ONVIFCamera

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

CANDIDATE_IPS = ["192.168.29.53", "192.168.1.4"]
ONVIF_PORTS = [8000, 80, 8080, 8899]
USERNAME = "admin"
PASSWORD = "123456"

RTSP_TEMPLATES = [
    "rtsp://{user}:{pwd}@{ip}:5543/a66abb5684c45962d887564f08346e8d/live/channel0",
    "rtsp://{user}:{pwd}@{ip}:554/live/ch0",
    "rtsp://{user}:{pwd}@{ip}:554/onvif1",
    "rtsp://{user}:{pwd}@{ip}:554/Streaming/Channels/101",
    "rtsp://{user}:{pwd}@{ip}:554/h264Preview_01_main",
    "rtsp://{user}:{pwd}@{ip}:554/cam/realmonitor?channel=1&subtype=0",
    "rtsp://{user}:{pwd}@{ip}:554/ch01.264",
]


def test_port(ip: str, port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.5)
    try:
        res = s.connect_ex((ip, port))
        return res == 0
    except Exception:
        return False
    finally:
        s.close()


def test_rtsp_stream(url: str, timeout_sec: float = 3.0) -> bool:
    print(f"Testing RTSP stream: {url}")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("  -> Failed to open stream.")
        cap.release()
        return False

    start = time.time()
    while time.time() - start < timeout_sec:
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"  -> SUCCESS! Captured frame ({w}x{h}).")
            cap.release()
            return True
        time.sleep(0.1)

    print("  -> Timeout reading frame.")
    cap.release()
    return False


def inspect_onvif(ip: str, port: int):
    print(f"\n--- Querying ONVIF service on {ip}:{port} ---")
    try:
        cam = ONVIFCamera(ip, port, USERNAME, PASSWORD)
        media = cam.create_media_service()
        profiles = media.GetProfiles()
        print(f"Found {len(profiles)} ONVIF Profile(s):")

        for idx, prof in enumerate(profiles):
            name = prof.Name if hasattr(prof, "Name") else f"Profile_{idx}"
            token = prof.token
            print(f"\nProfile [{idx + 1}]: Name='{name}', Token='{token}'")

            try:
                uri_obj = media.GetStreamUri({
                    "StreamSetup": {
                        "Stream": "RTP-Unicast",
                        "Transport": {"Protocol": "RTSP"}
                    },
                    "ProfileToken": token
                })
                uri = uri_obj.Uri
                # Inject auth credentials if missing
                if "@" not in uri and "rtsp://" in uri:
                    uri = uri.replace("rtsp://", f"rtsp://{USERNAME}:{PASSWORD}@")
                print(f"  RTSP URI: {uri}")
                test_rtsp_stream(uri)
            except Exception as e:
                print(f"  Could not retrieve Stream URI: {e}")

    except Exception as e:
        print(f"ONVIF query failed on port {port}: {e}")


def main():
    print("=" * 60)
    print("        IP Camera & RTSP Stream Discovery Tool         ")
    print("=" * 60)

    for ip in CANDIDATE_IPS:
        print(f"\n[Scanning Target IP: {ip}]")
        open_ports = []
        for port in [80, 554, 5543, 8000, 8080, 8899]:
            if test_port(ip, port):
                open_ports.append(port)
                print(f"  [OPEN] Port {port}")

        if not open_ports:
            print("  No common ports open or device offline.")
            continue

        # Test ONVIF on open management ports
        for port in [p for p in open_ports if p in ONVIF_PORTS]:
            inspect_onvif(ip, port)

        # Test Known RTSP templates
        print(f"\n--- Testing Candidate RTSP URLs for {ip} ---")
        for tmpl in RTSP_TEMPLATES:
            test_url = tmpl.format(user=USERNAME, pwd=PASSWORD, ip=ip)
            test_rtsp_stream(test_url, timeout_sec=2.5)


if __name__ == "__main__":
    main()
