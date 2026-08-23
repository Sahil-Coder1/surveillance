from onvif import ONVIFCamera

camera = ONVIFCamera(
    "192.168.29.53",
    8000,
    "admin",
    "123456"
)

media = camera.create_media_service()

profiles = media.GetProfiles()

print("Available Profiles:\n")

for profile in profiles:
    print(profile.Name, profile.token)

profile = profiles[0]

uri = media.GetStreamUri({
    "StreamSetup": {
        "Stream": "RTP-Unicast",
        "Transport": {
            "Protocol": "RTSP"
        }
    },
    "ProfileToken": profile.token
})

print("\nRTSP URI:")
print(uri.Uri)