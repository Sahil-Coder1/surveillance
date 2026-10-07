import socket

ip = "192.168.29.53"

ports = [80, 81, 554, 8000, 8080, 8899, 8999]

for port in ports:
    s = socket.socket()
    s.settimeout(1)

    result = s.connect_ex((ip, port))

    if result == 0:
        print(f"Port {port} is OPEN")

    s.close()