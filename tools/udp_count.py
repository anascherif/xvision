import socket, struct, time, collections, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("0.0.0.0", 5005)); s.settimeout(0.5)
cnt = collections.Counter(); t0 = time.time()
while time.time() - t0 < float(sys.argv[1] if len(sys.argv) > 1 else 10):
    try: d, a = s.recvfrom(4096)
    except socket.timeout: continue
    magic = struct.unpack_from("<I", d)[0] if len(d) >= 4 else 0
    tx = ":".join(f"{b:02x}" for b in d[-6:]) if magic == 0xC5110001 and d[19] & 0x80 else "-"
    cnt[(a[0], hex(magic), d[4] if len(d) > 4 else -1, len(d), tx)] += 1
for k, v in cnt.most_common(): print(v, k)
print("total", sum(cnt.values()))
