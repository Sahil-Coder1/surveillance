"""
Network and Local Camera Discovery Module.
"""

import os
import socket
import ipaddress
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List
import cv2

logger = logging.getLogger("Surveillance.Discovery")
RTSP_PORTS = [554, 5543]


def get_local_subnet() -> str:
    """Detects active IPv4 local subnet."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return str(ipaddress.IPv4Network(f"{local_ip}/24", strict=False))
    except Exception:
        return "192.168.29.0/24"


def check_port(ip: str, port: int, timeout: float = 0.25) -> bool:
    """Fast TCP socket connectivity check."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((ip, port)) == 0
    except Exception:
        return False
    finally:
        s.close()


def scan_local_webcam() -> List[Dict[str, Any]]:
    """Quickly checks for an accessible local webcam."""
    webcams = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            webcams.append({
                "label": f"Local Webcam ({w}x{h})",
                "source": 0,
                "mirror": True,
                "type": "webcam"
            })
        cap.release()
    return webcams


def discover_all_cameras(subnet: str = None) -> Dict[str, Dict[str, Any]]:
    """Discovers available cameras: local webcam, preset network cameras, and subnet cameras."""
    from config import CAMERA_PRESETS

    all_cameras: Dict[str, Dict[str, Any]] = {}
    counter = 1

    # 1. Detect local webcam
    for cam in scan_local_webcam():
        all_cameras[str(counter)] = cam
        counter += 1

    # 2. Check configured camera presets
    for _, preset in CAMERA_PRESETS.items():
        if check_port(preset.ip, preset.port, timeout=0.3):
            all_cameras[str(counter)] = {
                "label": f"{preset.name} - HD Main Stream",
                "source": preset.main_url,
                "mirror": False,
                "type": "rtsp"
            }
            counter += 1
            all_cameras[str(counter)] = {
                "label": f"{preset.name} - Fast Sub Stream",
                "source": preset.sub_url,
                "mirror": False,
                "type": "rtsp"
            }
            counter += 1

    # 3. If no presets responded, probe subnet for any active RTSP streams
    if counter == 1:
        subnet = subnet or get_local_subnet()
        net = ipaddress.IPv4Network(subnet, strict=False)
        hosts = [str(ip) for ip in net.hosts()]

        def probe(ip: str):
            for port in RTSP_PORTS:
                if check_port(ip, port, timeout=0.15):
                    return ip, port
            return None

        with ThreadPoolExecutor(max_workers=50) as pool:
            for res in pool.map(probe, hosts):
                if res:
                    ip, port = res
                    all_cameras[str(counter)] = {
                        "label": f"IP Camera ({ip}:{port})",
                        "source": f"rtsp://admin:123456@{ip}:{port}/live/channel0",
                        "mirror": False,
                        "type": "rtsp"
                    }
                    counter += 1

    return all_cameras
