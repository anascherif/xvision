"""Windows replacement for the kit's firmware/build.py build step.

  python firmware_win/build_win.py

ESP-IDF's install/export .bat files refuse to run when MSYSTEM is set (Git Bash sets it),
and the kit's build step needs bash + export.sh, so the IDF part runs through a generated .bat.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(os.path.dirname(HERE), "wifi-sensing-kit")
IDF_TOOLS = os.environ.get("IDF_TOOLS_PATH", r"C:\esp\.espressif")
sys.path.insert(0, os.path.join(KIT, "firmware"))
sys.path.insert(0, KIT)
import build as kit_build  # noqa: E402
import kitconfig  # noqa: E402


def bat_script(idf: str, proj: str, overlays: str, incremental: bool = False) -> str:
    d = f'-DSDKCONFIG_DEFAULTS="{overlays}"'
    clean = [] if incremental else [
        "if exist build rmdir /s /q build",
        "if exist sdkconfig del sdkconfig",
        f"idf.py {d} set-target esp32s3 || exit /b 1",
    ]
    return "\r\n".join([
        "@echo off",
        "set MSYSTEM=",
        f"set IDF_TOOLS_PATH={IDF_TOOLS}",
        f'call "{idf}\\export.bat" || exit /b 1',
        f'cd /d "{proj}"',
        *clean,
        f"idf.py {d} build || exit /b 1",
        "",
    ])


def build(c, incremental=False):
    idf = os.path.normpath(c["firmware"]["idf_path"])
    if not os.path.exists(os.path.join(idf, "export.bat")):
        sys.exit(f"ESP-IDF not found at {idf}")
    with open(os.path.join(kit_build.HERE, "sdkconfig.defaults.kit")) as src, \
            open(os.path.join(kit_build.PROJ, "sdkconfig.defaults.kit"), "w") as dst:
        dst.write(src.read())
    overlays = ["sdkconfig.defaults"] + (["sdkconfig.defaults.devkitc"] if c["firmware"].get("devkitc", True) else []) + ["sdkconfig.defaults.kit"]
    bat = os.path.join(HERE, "_build.bat")
    with open(bat, "w", newline="") as f:
        f.write(bat_script(idf, os.path.normpath(kit_build.PROJ), ";".join(overlays), incremental))
    env = {k: v for k, v in os.environ.items() if k != "MSYSTEM"}
    r = subprocess.run(["cmd", "/c", bat], env=env)
    if r.returncode:
        sys.exit(f"build failed (exit {r.returncode})")
    print(f"\nbuilt: {os.path.join(kit_build.PROJ, 'build', 'esp32-csi-node.bin')}")


if __name__ == "__main__":
    c = kitconfig.load()
    kit_build.fetch()
    kit_build.kit_header(c)
    build(c, incremental="--incremental" in sys.argv)
