# SXSG-Native

Native arm64 Android port of **Sonic X Shadow Generations** (`01005EA01C0FC000`), running both **Shadow Generations** and **Sonic Generations** via a Horizon OS HLE runtime and NVN-to-Vulkan backend built on [nx2android](https://github.com/shirai91/nx2android) and [nxnative](https://github.com/seedds/nxnative).

> **Bring your own legally dumped v0 (`1.00`) `.nsp` or `.xci` and `prod.keys`.**  
> This repository contains no copyrighted game assets, ROMs/NSPs/XCIs, keys, shaders, or APKs.

## Requirements

- **OS:** Android 10+ (`arm64-v8a`)
- **RAM:** 6+ GB (automatic `540p` / `Low` survival tier on 6 GB; 8–12+ GB recommended)
- **GPU:** Vulkan 1.1+ — Adreno (bundled Mesa Turnip + custom driver import), ARM Mali (experimental), Samsung Xclipse (experimental)
- **Storage:** **15+ GB** free internal or SD card storage after unpacking (**~20 GB** free recommended during first-run extraction)

## Key Features

- **Full Dual-Game Support:** Both **Shadow Generations** and **Sonic Generations** (`30` / `60` / `120 FPS`, `360p`–`1080p`, `0.50x`–`1.00x` 3D scale, `Low` / `Medium` / `High` presets, FSR 1.0).
- **LSFG Frame Generation (`2x` / `3x`):** Import `Lossless.dll` from the in-game **Game** tab for smoothed 60/90/120 Hz output.
- **Update & DLC Installer:** Install `.nsp`/`.xci` updates (BKTR RomFS delta) and `.nsp` DLCs either during first-run setup or from the in-game **Game** tab.
- **Nintendo / Xbox / PlayStation Layouts:** Official in-game button prompts and matching virtual gamepad themes for all 3 layouts, plus **automatic detection** of physical controllers (Sony, Nintendo, Xbox) with automatic virtual gamepad hiding.
- **Auto Optimization:** Automatic first-run graphics/resolution tiering for 4 GB RAM, older Adreno, Mali, and Xclipse devices, plus Mali UBO shader fixes and chunked memory stability tuning.
- **SD Card & Save Manager:** Choose internal or SD card storage with free-space display, plus Save Export / Import.

## Quick Start

1. Download **`SXSG-Native-v1.2.apk`** from [GitHub Releases](../../releases) and install it.
2. Launch the app and select your **v0 (`1.00`) `.nsp` or `.xci`** dump and **`prod.keys`** (optionally also select an Update and DLC `.nsp` files, and choose Internal or SD Card storage).
3. Tap **Unpack**. Once extraction finishes, the game starts automatically.

## Logs

Runtime logs are saved to `/sdcard/Android/media/org.nx2a.t01005ea01c0fc000/log.txt` (`log.prev.txt` for the previous run).

## Verified Target Builds

| Game | Version | Main Build ID |
|---|---|---|
| **Shadow Generations** (Program 0) | v0 (`1.00`) | `29245e5bfa9bc355b168da16e9346b2a` |
| **Sonic Generations** (Program 1) | v0 (`1.00`) | `cf18321e388fe490cdf35e548c70716f` |

## Credits

- [nx2android](https://github.com/shirai91/nx2android) & [nxnative](https://github.com/seedds/nxnative)
- LSFG Vulkan compute integration (GPL-3.0-or-later) adapted from [BOTWRecompAndroid](https://github.com/mamcjr/BOTWRecompAndroid) / `lsfg-vk`
