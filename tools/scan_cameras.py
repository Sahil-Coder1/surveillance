import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.discovery import discover_all_cameras, get_local_subnet

def main():
    subnet = get_local_subnet()
    print(f"Scanning local network subnet: {subnet}...")
    cams = discover_all_cameras(subnet)

    print("\n" + "=" * 65)
    print("               AVAILABLE CAMERAS DISCOVERED                   ")
    print("=" * 65)

    if not cams:
        print("No cameras detected on the network or local USB.")
    else:
        for idx, info in cams.items():
            print(f"  [{idx}] {info['label']}")
            print(f"      Source: {info['source']}")
            print("-" * 65)

if __name__ == "__main__":
    main()
