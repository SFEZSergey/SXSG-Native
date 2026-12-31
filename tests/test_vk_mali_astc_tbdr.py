import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASTC_HDR = ROOT / "nxnative/dm/android/gfx_vk_bc1_astc.h"


def rgb565_to_rgb8(c: int) -> tuple[int, int, int]:
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)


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


def decode_astc4x4_spec(block: bytes) -> list[tuple[int, int, int, int]]:
    """Strict Khronos ASTC 4x4 decoder for block modes 0x042 (CEM 8) and 0x441 (CEM 12)."""
    lo, hi = struct.unpack("<QQ", block)
    val = lo | (hi << 64)
    mode = val & 0x7FF
    part = (val >> 11) & 0x3
    assert part == 0, f"expected 1 partition, got {part + 1}"
    cem = (val >> 13) & 0xF

    # Decode block mode per Khronos ASTC Table C.2.7 (bits 3:2 == 00, bits 1:0 != 00)
    assert (mode & 0xC) == 0 and (mode & 0x3) != 0, f"unexpected mode {mode:#x}"
    d = (mode >> 10) & 1
    h = (mode >> 9) & 1
    b_dim = (mode >> 7) & 3
    a_dim = (mode >> 5) & 3
    r0 = (mode >> 4) & 1
    r2 = (mode >> 1) & 1
    r1 = mode & 1
    w_grid = b_dim + 4
    h_grid = a_dim + 2
    r_val = (r2 << 2) | (r1 << 1) | r0
    assert (w_grid, h_grid) == (4, 4), f"expected 4x4 grid, got {w_grid}x{h_grid}"
    assert h == 0

    def get_ep(i: int) -> int:
        return (val >> (17 + 8 * i)) & 0xFF

    # Reverse top 32 bits (weights are stored MSB-down from bit 127)
    w_rev = (val >> 96) & 0xFFFFFFFF
    w32 = int(f"{w_rev:032b}"[::-1], 2)

    if d == 0:
        assert r_val == 4, f"expected R=4 (2-bit weights), got {r_val}"
        assert cem == 8, f"expected CEM 8, got {cem}"
        v = [get_ep(i) for i in range(6)]
        assert v[1] + v[3] + v[5] >= v[0] + v[2] + v[4], "blue contraction triggered!"
        e0 = (v[0], v[2], v[4], 255)
        e1 = (v[1], v[3], v[5], 255)
        unq_w = (0, 21, 43, 64)
        out = []
        for i in range(16):
            w = unq_w[(w32 >> (2 * i)) & 3]
            px = tuple((e0[c] * (64 - w) + e1[c] * w + 32) >> 6 for c in range(4))
            out.append(px)
        return out
    else:
        assert r_val == 2, f"expected R=2 (1-bit weights), got {r_val}"
        assert cem == 12, f"expected CEM 12, got {cem}"
        ccs = (val >> 94) & 3
        assert ccs == 3, f"expected CCS=3 (Alpha), got {ccs}"
        v = [get_ep(i) for i in range(8)]
        assert v[1] + v[3] + v[5] >= v[0] + v[2] + v[4], "blue contraction triggered!"
        e0 = (v[0], v[2], v[4], v[6])
        e1 = (v[1], v[3], v[5], v[7])
        out = []
        for i in range(16):
            pair = (w32 >> (2 * i)) & 3
            w_rgb = 64 if (pair & 1) else 0
            w_a = 64 if (pair & 2) else 0
            r = (e0[0] * (64 - w_rgb) + e1[0] * w_rgb + 32) >> 6
            g = (e0[1] * (64 - w_rgb) + e1[1] * w_rgb + 32) >> 6
            b = (e0[2] * (64 - w_rgb) + e1[2] * w_rgb + 32) >> 6
            a = (e0[3] * (64 - w_a) + e1[3] * w_a + 32) >> 6
            out.append((r, g, b, a))
        return out


class TestMaliAstcTranscoder(unittest.TestCase):
    def test_bc1_to_astc4x4_spec_conformance(self):
        cases = [
            # (is_rgba, c0, c1, idx)
            (0, 0xF800, 0x001F, 0xE4E4E4E4),  # opaque c0 > c1, s0 == s1
            (0, 0xFFFF, 0x0000, 0x391B72C6),  # opaque c0 > c1, s1 < s0 (must swap!)
            (0, 0x8410, 0x7BEF, 0x01234567),  # opaque c0 > c1, close endpoints
            (1, 0x001F, 0xF800, 0x01201201),  # 3-color c0 <= c1, no idx==3
            (1, 0x07E0, 0xF800, 0x3F013013),  # 3-color BC1_RGBA with punch-through idx==3
            (1, 0x0000, 0xFFFF, 0xFFFFFFFF),  # all transparent BC1_RGBA
        ]
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "test_astc.c"
            bin_path = Path(td) / "test_astc"
            c_path.write_text(f"""
#include <stdio.h>
#include <stdint.h>
#include "{ASTC_HDR}"
int main(void) {{
    uint8_t in[9], out[16];
    while (fread(in, 1, 9, stdin) == 9) {{
        vk_bc1_block_to_astc4x4(in[0], in + 1, out);
        fwrite(out, 1, 16, stdout);
    }}
    return 0;
}}
""")
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(bin_path)], check=True)
            stdin_bytes = b"".join(struct.pack("<BHHI", is_rgba, c0, c1, idx) for is_rgba, c0, c1, idx in cases)
            res = subprocess.run([str(bin_path)], input=stdin_bytes, capture_output=True, check=True)
            self.assertEqual(len(res.stdout), 16 * len(cases))

            for k, (is_rgba, c0, c1, idx) in enumerate(cases):
                bc1_blk = struct.pack("<HHI", c0, c1, idx)
                astc_blk = res.stdout[16 * k : 16 * (k + 1)]
                ref = decode_bc1_ref(bc1_blk, bool(is_rgba))
                got = decode_astc4x4_spec(astc_blk)
                for i, (rp, gp) in enumerate(zip(ref, got)):
                    self.assertEqual(rp[3], gp[3], f"case {k} px {i} alpha mismatch: {rp} vs {gp}")
                    if c0 > c1:
                        # Opaque 4-color BC1 -> ASTC 4x4 CEM 8 must match within +-2/255
                        for ch in range(3):
                            self.assertLessEqual(abs(rp[ch] - gp[ch]), 2, f"case {k} px {i} ch {ch}: {rp} vs {gp}")


if __name__ == "__main__":
    unittest.main()
