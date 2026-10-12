"""
Query camera ONVIF profiles and stream URLs.
"""
from onvif import ONVIFCamera

def get_camera_streams(ip="192.168.29.53", port=8000, user="admin", password="123456"):
    print(f"Connecting to ONVIF Camera at {ip}:{port}...")
    try:
        cam = ONVIFCamera(ip, port, user, password)
        media = cam.create_media_service()
        profiles = media.GetProfiles()
        print(f"\nDiscovered {len(profiles)} Available Stream Profile(s):\n")

        for idx, profile in enumerate(profiles):
            token = profile.token
            name = getattr(profile, "Name", f"Profile_{idx}")
            encoding = getattr(profile.VideoEncoderConfiguration, "Encoding", "N/A") if hasattr(profile, "VideoEncoderConfiguration") else "N/A"
            res = ""
            if hasattr(profile, "VideoEncoderConfiguration") and hasattr(profile.VideoEncoderConfiguration, "Resolution"):
                r = profile.VideoEncoderConfiguration.Resolution
                res = f"{r.Width}x{r.Height}"

            try:
                uri_info = media.GetStreamUri({
                    "StreamSetup": {
                        "Stream": "RTP-Unicast",
                        "Transport": {"Protocol": "RTSP"}
                    },
                    "ProfileToken": token
                })
                raw_uri = uri_info.Uri
                # Format full authenticated URL
                if "@" not in raw_uri:
                    auth_uri = raw_uri.replace("rtsp://", f"rtsp://{user}:{password}@")
                else:
                    auth_uri = raw_uri

                print(f"Profile [{idx + 1}]: {name}")
                print(f"  Token:      {token}")
                print(f"  Resolution: {res} ({encoding})")
                print(f"  RTSP URL:   {auth_uri}")
                print("-" * 50)
            except Exception as e:
                print(f"  Error getting URI for {name}: {e}")

    except Exception as e:
        print(f"Failed to query ONVIF service: {e}")

if __name__ == "__main__":
    get_camera_streams()
