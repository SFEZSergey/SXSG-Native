#!/usr/bin/env python3
"""Compile NX2A Java classes and pack the self-contained SXSG first-run APK."""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ANDROID_DIR = ROOT / "nxnative/dm/android"
JAVA_DIR = ANDROID_DIR / "java/org/nx2a"
MKAPK = ANDROID_DIR / "apk/mkapk.py"
THEMES_DIR = ANDROID_DIR / "themes/sxsg"
FONT_DIR = ROOT / "nxnative/dm/third_party/fusion-pixel-font"

OVERLAY_FILES = (
    "theme.tsv",
    "phone.png",
    "tablet.png",
    "sonic_standard_theme.tsv",
    "sonic_standard_phone.png",
    "sonic_standard_tablet.png",
    "sonic_standard_xbox_phone.png",
    "sonic_standard_xbox_tablet.png",
    "sonic_standard_ps_phone.png",
    "sonic_standard_ps_tablet.png",
    "sonic_classic_theme.tsv",
    "sonic_classic_phone.png",
    "sonic_classic_tablet.png",
    "sonic_classic_xbox_phone.png",
    "sonic_classic_xbox_tablet.png",
    "sonic_classic_ps_phone.png",
    "sonic_classic_ps_tablet.png",
    "shadow_standard_theme.tsv",
    "shadow_standard_phone.png",
    "shadow_standard_tablet.png",
    "shadow_standard_xbox_phone.png",
    "shadow_standard_xbox_tablet.png",
    "shadow_standard_ps_phone.png",
    "shadow_standard_ps_tablet.png",
    "shadow_classic_theme.tsv",
    "shadow_classic_phone.png",
    "shadow_classic_tablet.png",
    "shadow_classic_xbox_phone.png",
    "shadow_classic_xbox_tablet.png",
    "shadow_classic_ps_phone.png",
    "shadow_classic_ps_tablet.png",
    "shadow_xbox_btnimg.bc7.z",
    "shadow_ps_btnimg.bc7.z",
    "sonic_ps_band.bc7.z",
)

ADRENOTOOLS_LIBS = (
    "libadrenotools.so",
    "libhook_impl.so",
    "libmain_hook.so",
    "libfile_redirect_hook.so",
    "libgsl_alloc_hook.so",
)


def find_sdk_tools(sdk_root: Path) -> tuple[str, Path, Path]:
    javac = shutil.which("javac")
    if not javac:
        raise FileNotFoundError("javac not found in PATH")
    def ver(p: Path) -> tuple[int, ...]:
        return tuple(int(x) for x in re.findall(r"\d+", p.parent.name))
    platforms = list((sdk_root / "platforms").glob("android-*/android.jar"))
    d8s = list((sdk_root / "build-tools").glob("*/d8" + (".bat" if os.name == "nt" else "")))
    if not platforms or not d8s:
        raise FileNotFoundError(f"Android SDK platform or d8 not found under {sdk_root}")
    return javac, max(platforms, key=ver), max(d8s, key=ver)


def find_ndk_cxx_tools(ndk_root: Path) -> tuple[Path, Path]:
    for host_tag in ("linux-aarch64", "linux-x86_64"):
        prebuilt = ndk_root / "toolchains/llvm/prebuilt" / host_tag
        cxx = prebuilt / "sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
        strip = prebuilt / ("bin/llvm-strip.exe" if os.name == "nt" else "bin/llvm-strip")
        if cxx.is_file() and strip.is_file():
            return cxx, strip
    raise FileNotFoundError(f"libc++_shared.so or llvm-strip not found under NDK {ndk_root}")


def compile_dex(sdk_root: Path, work_dir: Path) -> Path:
    javac, android_jar, d8 = find_sdk_tools(sdk_root)
    classes_dir = work_dir / "classes"
    dex_dir = work_dir / "dex"
    shutil.rmtree(classes_dir, ignore_errors=True)
    shutil.rmtree(dex_dir, ignore_errors=True)
    classes_dir.mkdir(parents=True)
    dex_dir.mkdir(parents=True)

    sources = sorted(JAVA_DIR.glob("*.java"))
    if not sources:
        raise FileNotFoundError(f"No Java sources under {JAVA_DIR}")
    subprocess.run(
        [javac, "-encoding", "UTF-8", "-source", "8", "-target", "8", "-classpath", str(android_jar), "-d", str(classes_dir), *[str(s) for s in sources]],
        check=True,
    )
    class_files = sorted(classes_dir.rglob("*.class"))
    subprocess.run(
        [str(d8), "--min-api", "29", "--lib", str(android_jar), "--output", str(dex_dir), *[str(c) for c in class_files]],
        check=True,
    )
    dex = dex_dir / "classes.dex"
    if not dex.is_file():
        raise FileNotFoundError(f"d8 did not produce {dex}")
    return dex


def font_assets() -> list[tuple[str, Path]]:
    out = [
        ("font/ui.bin", FONT_DIR / "fusion-pixel-12px-proportional-zh_tw.nxpf"),
        ("font/OFL.txt", FONT_DIR / "OFL.txt"),
    ]
    for p in sorted((FONT_DIR / "LICENSES").rglob("*.txt")):
        out.append(("font/" + str(p.relative_to(FONT_DIR)).replace(os.sep, "/"), p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build self-contained SXSG opt24 APK with first-run NSP setup launcher.")
    ap.add_argument("--libdmhost", type=Path, required=True)
    ap.add_argument("--sxmp", type=Path, required=True)
    ap.add_argument("--shadow-shaders", type=Path, required=True)
    ap.add_argument("--sonic-shaders", type=Path, required=True)
    ap.add_argument("--driver", type=Path, default=ROOT / ".work/final-artifacts/libvulkan_freedreno.so")
    ap.add_argument("--adrenotools-dir", type=Path, default=ANDROID_DIR / "out/01005EA01C0FC000-release")
    ap.add_argument("--icons-dir", type=Path, default=ROOT / ".work/sxsg-input/01005EA01C0FC000_build/android")
    ap.add_argument("--key", type=Path, default=Path("/data/data/com.termux/files/home/.config/nx2android/signing-key.json"))
    ap.add_argument("--sdk-root", type=Path, default=Path(os.environ.get("ANDROID_HOME") or "/data/data/com.termux/files/home/Android/Sdk"))
    ap.add_argument("--ndk", type=Path, default=Path(os.environ.get("ANDROID_NDK_HOME") or "/data/data/com.termux/files/home/Android/Sdk/ndk/29.0.14206865"))
    ap.add_argument("--cxx-shared", type=Path, help="Optional explicit path to libc++_shared.so (otherwise stripped from --ndk)")
    ap.add_argument("--version-code", type=int, default=5)
    ap.add_argument("--version-name", default="1.00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    for p in (args.libdmhost, args.sxmp, args.shadow_shaders, args.sonic_shaders, args.driver, args.key):
        if not p.is_file():
            raise SystemExit(f"Missing required input: {p}")

    extra_sos = [args.driver] + [args.adrenotools_dir / n for n in ADRENOTOOLS_LIBS]
    for p in extra_sos:
        if not p.is_file():
            raise SystemExit(f"Missing extra .so: {p}")

    assets: list[tuple[str, Path]] = []
    for name in OVERLAY_FILES:
        p = THEMES_DIR / name
        if not p.is_file():
            raise SystemExit(f"Missing theme asset: {p}")
        assets.append((f"overlay/{name}", p))
    assets.extend(font_assets())
    assets.append(("patches/sxsg_mods.bin", args.sxmp))
    assets.append(("shaders/shadow.dmsv", args.shadow_shaders))
    assets.append(("shaders/sonic.dmsv", args.sonic_shaders))

    with tempfile.TemporaryDirectory(prefix="sxsg-apk-") as tmp:
        tmp_path = Path(tmp)
        dex = compile_dex(args.sdk_root, tmp_path)
        if args.cxx_shared:
            cxx_so = args.cxx_shared
            if not cxx_so.is_file():
                raise SystemExit(f"Missing --cxx-shared: {cxx_so}")
        else:
            src_cxx, llvm_strip = find_ndk_cxx_tools(args.ndk)
            cxx_so = tmp_path / "libc++_shared.so"
            shutil.copyfile(src_cxx, cxx_so)
            subprocess.run([str(llvm_strip), "--strip-unneeded", str(cxx_so)], check=True)
        cmd = [
            sys.executable,
            str(MKAPK),
            str(args.libdmhost),
            str(args.out),
            str(args.key),
            "--package", "org.nx2a.t01005ea01c0fc000",
            "--label", "Sonic X Shadow Generations",
            "--lib", "dmhost",
            "--version-code", str(args.version_code),
            "--version-name", args.version_name,
            "--landscape",
            "--dex", str(dex),
            "--activity", "org.nx2a.GameActivity",
            "--companion-program",
            "--setup-launcher",
            "--release",
        ]
        icon = args.icons_dir / "icon.png"
        icon_fg = args.icons_dir / "icon_fg.png"
        icon_bg = args.icons_dir / "icon_bg.png"
        if not icon.is_file():
            raise SystemExit(f"Missing required app icon: {icon}")
        cmd += ["--icon", str(icon)]
        if icon_fg.is_file() and icon_bg.is_file():
            cmd += ["--icon-fg", str(icon_fg), "--icon-bg", str(icon_bg)]
        for aname, apath in assets:
            cmd += ["--asset", f"{aname}={apath}"]
        for so in extra_sos + [cxx_so]:
            cmd += ["--extra-so", str(so)]

        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
