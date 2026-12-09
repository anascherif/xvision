"""Flash + provision every configured board plugged in over USB (Windows).

  python firmware_win/flash_win.py             # full flash + WiFi/node settings
  python firmware_win/flash_win.py --app-only  # program only, keeps settings

The kit's flash.py passes --password-file, but RuView v0.8.8's provision.py only accepts
--password, so provisioning is replaced here. The password is read from the user's file and
never printed: any tool output is shown with it masked.
"""
import os, subprocess, sys

KIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wifi-sensing-kit")
sys.path.insert(0, os.path.join(KIT, "firmware"))
sys.path.insert(0, KIT)
import kitconfig  # noqa: E402
import flash as kit_flash  # noqa: E402
from discover import ports, mac_of, native  # noqa: E402


def mask(text: str, secret: str) -> str:
    return text.replace(secret, "********") if secret else text


def provision(dev, c, node_id):
    with open(c["wifi"]["password_file"], encoding="utf-8") as f:
        pw = f.read().strip("\r\n")
    r = subprocess.run([sys.executable, os.path.join(kit_flash.PROJ, "provision.py"), "--port", dev, "--chip", "esp32s3",
                        "--ssid", c["wifi"]["ssid"], "--password", pw,
                        "--target-ip", c["host"]["ip"], "--target-port", str(c["host"]["udp_port"]), "--node-id", str(node_id)],
                       capture_output=True, text=True, cwd=kit_flash.PROJ)
    for name in ("nvs_provision.bin", "nvs_config.csv"):
        try:
            os.remove(os.path.join(kit_flash.PROJ, name))
        except FileNotFoundError:
            pass
    ok = r.returncode == 0
    return ok, mask((r.stdout + r.stderr)[-800:], pw)


def main():
    c = kitconfig.load()
    app_only = "--app-only" in sys.argv
    if not os.path.exists(os.path.join(kit_flash.B, "esp32-csi-node.bin")):
        sys.exit("no firmware built yet: run python firmware_win/build_win.py")
    by_mac = {b["mac"]: b for b in c["boards"]}
    found = 0
    for p in ports():
        mac = mac_of(p.device)
        b = by_mac.get(mac)
        if not b:
            print(f"{p.device}: {mac} is not in config.yaml, skipped")
            continue
        found += 1
        name = f"board {b['id']} ({b['colour']})"
        ok, log = kit_flash.flash(p.device, c, app_only)
        if not ok:
            print(f"{p.device}: {name} FLASH FAILED\n{log[-600:]}")
            continue
        if not app_only:
            ok, log = provision(p.device, c, b["id"])
            if not ok:
                print(f"{p.device}: {name} flashed, but setting WiFi/node failed:\n{log}")
                continue
        if native(p):
            node, ssid, streaming = kit_flash.boot_check(p.device)
            status = (f"running as node {node}, joined {ssid!r}" + (", streaming" if streaming else " (not streaming yet)")) if ssid \
                else f"running as node {node}, NOT connected to WiFi: check the SSID, the password file and that it is 2.4 GHz"
        else:
            status = "flashed and provisioned (UART socket: boot log not read, it would reset the board)"
        print(f"{p.device}: {name}: {status}")
    if not found:
        print("no configured boards found on USB: run python wifi-sensing-kit/firmware/discover.py")
    else:
        print(f"\nboards send to {c['host']['ip']}:{c['host']['udp_port']}")


if __name__ == "__main__":
    main()
