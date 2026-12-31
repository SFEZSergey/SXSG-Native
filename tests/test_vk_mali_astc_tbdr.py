import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASTC_HDR = ROOT / "nxnative/dm/android/gfx_vk_bc1_astc.h"

EAC_MOD_TABLES = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
]


def rgb565_to_rgb8(c: int) -> tuple[int, int, int]:
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)


def decode_5trits_spec(T: int) -> tuple[int, int, int, int, int]:
    if ((T >> 2) & 7) == 7:
        C = (((T >> 5) & 7) << 2) | (T & 3)
        t4, t3 = 2, 2
    else:
        C = T & 0x1F
        if ((T >> 5) & 3) == 3:
            t4, t3 = 2, (T >> 7) & 1
        else:
            t4, t3 = (T >> 7) & 1, (T >> 5) & 3
    if (C & 3) == 3:
        t2 = 2
        t1 = (C >> 4) & 1
        c3 = (C >> 3) & 1
        c2 = (C >> 2) & 1
        t0 = (c3 << 1) | (c2 & (1 - c3))
    elif ((C >> 2) & 3) == 3:
        t2, t1, t0 = 2, 2, C & 3
    else:
        t2, t1, t0 = (C >> 4) & 1, (C >> 2) & 3, C & 3
    return t0, t1, t2, t3, t4


ASTC_UNQ_TRIT4 = (
      0, 255,  16, 239,  32, 223,  48, 207,  65, 190,  81, 174,  97, 158, 113, 142,
      5, 250,  21, 234,  38, 217,  54, 201,  70, 185,  86, 169, 103, 152, 119, 136,
     11, 244,  27, 228,  43, 212,  59, 196,  76, 179,  92, 163, 108, 147, 124, 131,
)


def unquant_bise_trit4(t: int, m: int) -> int:
    # Exact Khronos ASTC spec Table C.2.15 unquantization for range 0..47 (1 trit + 4 bits).
    return ASTC_UNQ_TRIT4[(t << 4) | m]


def decode_bc1_ref(block: bytes, is_rgba: bool) -> list[tuple[int, int, int, int]]:
    c0, c1, idx = struct.unpack("<HHI", block)
    r0, g0, b0 = rgb565_to_rgb8(c0)
    r1, g1, b1 = rgb565_to_rgb8(c1)
    if c0 > c1:
        pal = [
            (r0, g0, b0, 255),
            (r1, g1, b1, 255),
            ((2 * r0 + r1 + 1) // 3, (2 * g0 + g1 + 1) // 3, (2 * b0 + b1 + 1) // 3, 255),
            ((r0 + 2 * r1 + 1) // 3, (g0 + 2 * g1 + 1) // 3, (b0 + 2 * b1 + 1) // 3, 255),
        ]
    else:
        pal = [
            (r0, g0, b0, 255),
            (r1, g1, b1, 255),
            ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255),
            (0, 0, 0, 0 if is_rgba else 255),
        ]
    return [pal[(idx >> (2 * i)) & 3] for i in range(16)]


def decode_bc4_ref(block: bytes, is_signed: bool) -> list[int]:
    if is_signed:
        a0, a1 = struct.unpack("<bb", block[:2])
        a0 = -127 if a0 == -128 else a0
        a1 = -127 if a1 == -128 else a1
        if a0 > a1:
            pal = [a0, a1] + [int((7 - k) * a0 / 7 + k * a1 / 7) for k in range(1, 7)]
        else:
            pal = [a0, a1] + [int((5 - k) * a0 / 5 + k * a1 / 5) for k in range(1, 5)] + [-127, 127]
    else:
        a0, a1 = block[0], block[1]
        if a0 > a1:
            pal = [a0, a1] + [((7 - k) * a0 + k * a1 + 3) // 7 for k in range(1, 7)]
        else:
            pal = [a0, a1] + [((5 - k) * a0 + k * a1 + 2) // 5 for k in range(1, 5)] + [0, 255]
    bits = int.from_bytes(block[2:8], "little")
    return [pal[(bits >> (3 * i)) & 7] for i in range(16)]


def decode_bc3_ref(block: bytes) -> list[tuple[int, int, int, int]]:
    alphas = decode_bc4_ref(block[:8], False)
    rgbs = decode_bc1_ref(block[8:16], False)
    return [(r, g, b, a) for (r, g, b, _), a in zip(rgbs, alphas)]


def decode_eac_r11_spec(block: bytes, is_signed: bool) -> list[int]:
    word = int.from_bytes(block, "big")
    base = (word >> 56) & 0xFF
    if is_signed and base >= 128:
        base -= 256
    if is_signed and base == -128:
        base = -127
    mult = (word >> 52) & 0xF
    t_idx = (word >> 48) & 0xF
    tab = EAC_MOD_TABLES[t_idx]
    out = [0] * 16
    for y in range(4):
        for x in range(4):
            eac_p = x * 4 + y
            idx = (word >> (45 - 3 * eac_p)) & 7
            mod = tab[idx]
            if is_signed:
                v11 = base * 8 + mod * (1 if mult == 0 else mult * 8)
                v11 = max(-1023, min(1023, v11))
                out[y * 4 + x] = int(round(v11 / 8.0))
            else:
                v11 = base * 8 + 4 + mod * (1 if mult == 0 else mult * 8)
                v11 = max(0, min(2047, v11))
                out[y * 4 + x] = int(round((v11 - 4) / 8.0))
    return out


def decode_astc4x4_spec(block: bytes) -> list[tuple[int, int, int, int]]:
    """Strict Khronos ASTC 4x4 decoder for modes 0x042 (CEM 8/12), 0x441 (CEM 12), 0x442 (CEM 12 BISE trit+4)."""
    lo, hi = struct.unpack("<QQ", block)
    val = lo | (hi << 64)
    mode = val & 0x7FF
    part = (val >> 11) & 0x3
    assert part == 0
    cem = (val >> 13) & 0xF
    assert (mode & 0xC) == 0 and (mode & 0x3) != 0
    d = (mode >> 10) & 1
    h = (mode >> 9) & 1
    w_grid = ((mode >> 7) & 3) + 4
    h_grid = ((mode >> 5) & 3) + 2
    r_val = (((mode >> 1) & 1) << 2) | ((mode & 1) << 1) | ((mode >> 4) & 1)
    assert (w_grid, h_grid) == (4, 4) and h == 0

    def get_ep(i: int) -> int:
        return (val >> (17 + 8 * i)) & 0xFF

    if d == 0:
        assert r_val == 4 and cem in (8, 12)
        w_rev = (val >> 96) & 0xFFFFFFFF
        w32 = int(f"{w_rev:032b}"[::-1], 2)
        v = [get_ep(i) for i in range(6 if cem == 8 else 8)]
        assert v[1] + v[3] + v[5] >= v[0] + v[2] + v[4], "blue contraction triggered!"
        e0 = (v[0], v[2], v[4], 255 if cem == 8 else v[6])
        e1 = (v[1], v[3], v[5], 255 if cem == 8 else v[7])
        unq_w = (0, 21, 43, 64)
        return [
            tuple((e0[c] * (64 - unq_w[(w32 >> (2 * i)) & 3]) + e1[c] * unq_w[(w32 >> (2 * i)) & 3] + 32) >> 6 for c in range(4))
            for i in range(16)
        ]
    elif r_val == 2:
        assert cem == 12 and ((val >> 94) & 3) == 3
        w_rev = (val >> 96) & 0xFFFFFFFF
        w32 = int(f"{w_rev:032b}"[::-1], 2)
        v = [get_ep(i) for i in range(8)]
        assert v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]
        e0 = (v[0], v[2], v[4], v[6])
        e1 = (v[1], v[3], v[5], v[7])
        out = []
        for i in range(16):
            pair = (w32 >> (2 * i)) & 3
            w_rgb = 64 if (pair & 1) else 0
            w_a = 64 if (pair & 2) else 0
            out.append((
                (e0[0] * (64 - w_rgb) + e1[0] * w_rgb + 32) >> 6,
                (e0[1] * (64 - w_rgb) + e1[1] * w_rgb + 32) >> 6,
                (e0[2] * (64 - w_rgb) + e1[2] * w_rgb + 32) >> 6,
                (e0[3] * (64 - w_a) + e1[3] * w_a + 32) >> 6,
            ))
        return out
    else:
        # Dual-plane mode 0x442: R=4 (2-bit weights, 64 bits in 127..64), CCS=3 at 63..62, 8 endpoints in 45 bits (trit+4)
        assert r_val == 4 and cem == 12 and ((val >> 62) & 3) == 3
        ep = (val >> 17) & ((1 << 45) - 1)
        m = [
            (ep >> 0) & 15, (ep >> 6) & 15, (ep >> 12) & 15, (ep >> 17) & 15, (ep >> 23) & 15,
            (ep >> 28) & 15, (ep >> 34) & 15, (ep >> 40) & 15,
        ]
        T0 = ((ep >> 4) & 3) | (((ep >> 10) & 3) << 2) | (((ep >> 16) & 1) << 4) | (((ep >> 21) & 3) << 5) | (((ep >> 27) & 1) << 7)
        T1 = ((ep >> 32) & 3) | (((ep >> 38) & 3) << 2) | (((ep >> 44) & 1) << 4)
        t0, t1, t2, t3, t4 = decode_5trits_spec(T0)
        t5, t6, t7, _, _ = decode_5trits_spec(T1)
        ts = [t0, t1, t2, t3, t4, t5, t6, t7]
        v = [unquant_bise_trit4(ts[i], m[i]) for i in range(8)]
        assert v[1] + v[3] + v[5] >= v[0] + v[2] + v[4], f"blue contraction triggered: {v}"
        e0 = (v[0], v[2], v[4], v[6])
        e1 = (v[1], v[3], v[5], v[7])
        w64 = int(f"{hi:064b}"[::-1], 2)
        unq_w = (0, 21, 43, 64)
        out = []
        for i in range(16):
            nib = (w64 >> (4 * i)) & 15
            wr = unq_w[nib & 3]
            wa = unq_w[(nib >> 2) & 3]
            out.append((
                (e0[0] * (64 - wr) + e1[0] * wr + 32) >> 6,
                (e0[1] * (64 - wr) + e1[1] * wr + 32) >> 6,
                (e0[2] * (64 - wr) + e1[2] * wr + 32) >> 6,
                (e0[3] * (64 - wa) + e1[3] * wa + 32) >> 6,
            ))
        return out


class TestMaliAstcAndEacTranscoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        c_path = Path(cls._td.name) / "test_transcode.c"
        cls.bin_path = Path(cls._td.name) / "test_transcode"
        c_path.write_text(f"""
#include <stdio.h>
#include <stdint.h>
#include "{ASTC_HDR}"
int main(void) {{
    int op;
    while ((op = getchar()) != EOF) {{
        if (op == 0) {{
            uint8_t in[5];
            if (fread(in, 1, 5, stdin) != 5) return 1;
            putchar(vk_astc_pack_5trits(in[0], in[1], in[2], in[3], in[4]));
        }} else if (op == 1 || op == 2) {{
            uint8_t in[8], out[16];
            if (fread(in, 1, 8, stdin) != 8) return 1;
            vk_bc1_block_to_astc4x4(op == 2, in, out);
            fwrite(out, 1, 16, stdout);
        }} else if (op == 3) {{
            uint8_t in[16], out[16];
            if (fread(in, 1, 16, stdin) != 16) return 1;
            vk_bc3_block_to_astc4x4(in, out);
            fwrite(out, 1, 16, stdout);
        }} else if (op == 4 || op == 5) {{
            uint8_t in[8], out[8];
            if (fread(in, 1, 8, stdin) != 8) return 1;
            vk_bc4_block_to_eac_r11(op == 5, in, out);
            fwrite(out, 1, 8, stdout);
        }}
    }}
    return 0;
}}
""")
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(cls.bin_path)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_astc_pack_5trits_all_243_states(self):
        payload = bytearray()
        combos = []
        for t4 in range(3):
            for t3 in range(3):
                for t2 in range(3):
                    for t1 in range(3):
                        for t0 in range(3):
                            combos.append((t0, t1, t2, t3, t4))
                            payload.extend((0, t0, t1, t2, t3, t4))
        res = subprocess.run([str(self.bin_path)], input=bytes(payload), capture_output=True, check=True)
        self.assertEqual(len(res.stdout), 243)
        for combo, byte in zip(combos, res.stdout):
            self.assertEqual(decode_5trits_spec(byte), combo, f"mismatch for {combo}: byte={byte:#04x}")

    def test_bc1_to_astc4x4(self):
        cases = [
            (1, 0xF800, 0x001F, 0xE4E4E4E4),
            (1, 0xFFFF, 0x0000, 0x391B72C6),
            (2, 0x07E0, 0xF800, 0x3F013013),
            (2, 0x0000, 0xFFFF, 0xFFFFFFFF),
        ]
        payload = b"".join(struct.pack("<BHHI", op, c0, c1, idx) for op, c0, c1, idx in cases)
        res = subprocess.run([str(self.bin_path)], input=payload, capture_output=True, check=True)
        for k, (op, c0, c1, idx) in enumerate(cases):
            ref = decode_bc1_ref(struct.pack("<HHI", c0, c1, idx), op == 2)
            got = decode_astc4x4_spec(res.stdout[16 * k : 16 * (k + 1)])
            for rp, gp in zip(ref, got):
                self.assertEqual(rp[3], gp[3])
                if c0 > c1:
                    for ch in range(3):
                        self.assertLessEqual(abs(rp[ch] - gp[ch]), 2)

    def test_bc3_to_astc4x4(self):
        cases = [
            # Constant alpha 255 -> CEM 8
            struct.pack("<BB6sHHI", 255, 255, b"\x00" * 6, 0xF800, 0x001F, 0xE4E4E4E4),
            # Constant alpha 128 -> single-plane CEM 12
            struct.pack("<BB6sHHI", 128, 128, b"\x00" * 6, 0xFFFF, 0x0000, 0x391B72C6),
            # Variable alpha -> dual-plane mode 0x442 with BISE trit+4
            struct.pack("<BB6sHHI", 240, 20, bytes([0x88, 0x46, 0x12, 0xFA, 0x3C, 0x91]), 0xFFE0, 0x001F, 0x1B93E472),
            # Variable alpha with RGB swap required
            struct.pack("<BB6sHHI", 255, 0, bytes([0x07, 0xE0, 0x70, 0x0F, 0x11, 0x22]), 0xFFFF, 0x0000, 0xE41B27C6),
        ]
        payload = b"".join(b"\x03" + blk for blk in cases)
        res = subprocess.run([str(self.bin_path)], input=payload, capture_output=True, check=True)
        for k, blk in enumerate(cases):
            ref = decode_bc3_ref(blk)
            got = decode_astc4x4_spec(res.stdout[16 * k : 16 * (k + 1)])
            for rp, gp in zip(ref, got):
                if k < 2:
                    self.assertEqual(rp[3], gp[3])
                    for ch in range(3):
                        self.assertLessEqual(abs(rp[ch] - gp[ch]), 2)
                else:
                    # Variable alpha: 4-level alpha (max error <= ~45/255), 48-level RGB endpoints (max error <= ~6/255)
                    for ch in range(3):
                        self.assertLessEqual(abs(rp[ch] - gp[ch]), 8, f"case {k} RGB: {rp} vs {gp}")
                    self.assertLessEqual(abs(rp[3] - gp[3]), 48, f"case {k} Alpha: {rp} vs {gp}")

    def test_bc4_to_eac_r11_unorm_and_snorm(self):
        cases = [
            (4, struct.pack("<BB6s", 128, 128, b"\x00" * 6)),                                 # constant UNORM
            (4, struct.pack("<BB6s", 131, 125, bytes([0x88, 0x46, 0x12, 0xFA, 0x3C, 0x91]))), # smooth normal map UNORM
            (4, struct.pack("<BB6s", 220, 40, bytes([0x88, 0x46, 0x12, 0xFA, 0x3C, 0x91]))),  # gradient UNORM
            (4, struct.pack("<BB6s", 255, 0, bytes([0x07, 0xE0, 0x70, 0x0F, 0x11, 0x22]))),   # full range UNORM
            (5, struct.pack("<bb6s", 0, 0, b"\x00" * 6)),                                     # constant SNORM
            (5, struct.pack("<bb6s", 100, -90, bytes([0x88, 0x46, 0x12, 0xFA, 0x3C, 0x91]))), # gradient SNORM
        ]
        payload = b"".join(bytes([op]) + blk for op, blk in cases)
        res = subprocess.run([str(self.bin_path)], input=payload, capture_output=True, check=True)
        for k, (op, blk) in enumerate(cases):
            is_signed = op == 5
            ref = decode_bc4_ref(blk, is_signed)
            got = decode_eac_r11_spec(res.stdout[8 * k : 8 * (k + 1)], is_signed)
            max_err = max(abs(a - b) for a, b in zip(ref, got))
            self.assertLessEqual(max_err, 22, f"case {k} max_err={max_err}: ref={ref} got={got}")


if __name__ == "__main__":
    unittest.main()
