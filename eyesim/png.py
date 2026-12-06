"""A PNG writer and reader (numpy and zlib only; 8-bit grey, RGB or RGBA, not interlaced) and a 5 x 7 bitmap font for
scope labels."""
import struct
import zlib

import numpy as np


PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])


def write_png(path, rgb):
    """rgb: (H, W, 3) floats in [0, 1] or uint8."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    H, W, _ = a.shape
    raw = b"".join(b"\x00" + a[r].tobytes() for r in range(H))

    def chunk(tag, body):
        c = struct.pack(">I", len(body)) + tag + body
        return c + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def read_png(path):
    """(H, W, 3) floats in [0, 1] from an 8-bit, non-interlaced PNG (grey, grey+alpha, RGB or RGBA; alpha dropped)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG")
    pos, idat, hdr = 8, b"", None
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    W, H, depth, ctype, _, _, inter = hdr
    if depth != 8 or inter != 0 or ctype not in (0, 2, 4, 6):
        raise ValueError("only 8-bit non-interlaced grey/RGB/RGBA PNGs are read")
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8)
    stride = W * ch
    out = np.zeros((H, stride), dtype=np.int32)
    prev = np.zeros(stride, dtype=np.int32)
    for r in range(H):
        line = raw[r * (stride + 1):(r + 1) * (stride + 1)]
        ft, cur = int(line[0]), line[1:].astype(np.int32)
        rec = np.zeros(stride, dtype=np.int32)
        for i in range(stride):
            a = rec[i - ch] if i >= ch else 0
            b = prev[i]
            c = prev[i - ch] if i >= ch else 0
            if ft == 0:
                x = cur[i]
            elif ft == 1:
                x = cur[i] + a
            elif ft == 2:
                x = cur[i] + b
            elif ft == 3:
                x = cur[i] + (a + b) // 2
            else:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                x = cur[i] + (a if pa <= pb and pa <= pc else (b if pb <= pc else c))
            rec[i] = x & 255
        out[r] = rec
        prev = rec
    img = out.reshape(H, W, ch).astype(float) / 255.0
    if ch in (1, 2):
        return np.repeat(img[..., :1], 3, axis=2)
    return img[..., :3]


_GLYPHS = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    " ": ["00000"] * 7,
    "n": ["00000", "00000", "10110", "11001", "10001", "10001", "10001"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10001", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
}


def draw_text(img, text, x, y, colour, scale=1):
    """Draw text (digits, '.', '-', ' ', 'n', 'm', 'L') into img (H, W, 3) floats at top-left (x, y)."""
    for ch in text:
        g = _GLYPHS.get(ch, _GLYPHS[" "])
        for r, row in enumerate(g):
            for c, bit in enumerate(row):
                if bit == "1":
                    y0, x0 = y + r * scale, x + c * scale
                    img[y0:y0 + scale, x0:x0 + scale] = colour
        x += 6 * scale
    return img
