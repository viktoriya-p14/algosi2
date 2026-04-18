# myjpeg.py

import numpy as np
from PIL import Image

from quantization import scale_quant_table
from zigzag import zigzag, inverse_zigzag
from rle import rle_encode, rle_decode
from entropy import encode_dc, encode_ac, DC_HUFF, AC_HUFF
from dct import dct_block, idct_block_8x8


# ============================================================
# 1. ЗАПИСЬ / ЧТЕНИЕ MYJPEG (БИНАРНО, БЕЗ strip() !!!)
# ============================================================

def write_myjpeg(filename, width, height, quant_table, bitstream):
    with open(filename, "wb") as f:
        f.write(b"MYJPEG\n")
        f.write(f"{width} {height}\n".encode())

        for row in quant_table:
            f.write((" ".join(str(int(x)) for x in row) + "\n").encode())

        f.write(b"BITSTREAM\n")
        f.write(bitstream.encode("ascii"))

    print(f"[myjpeg] Файл {filename} записан.")


def read_myjpeg(filename):
    with open(filename, "rb") as f:
        magic = f.readline().strip()
        if magic != b"MYJPEG":
            raise ValueError("Неверный формат файла")

        w, h = map(int, f.readline().decode().split())

        quant_table = []
        for _ in range(8):
            quant_table.append(list(map(int, f.readline().decode().split())))

        marker = f.readline().strip()
        if marker != b"BITSTREAM":
            raise ValueError("Ожидался BITSTREAM")

        # ВАЖНО: НИКАКОГО strip() !!!
        bitstream = f.read().decode("ascii")

    print(f"[myjpeg] Файл {filename} прочитан.")
    return w, h, quant_table, bitstream


# ============================================================
# 2. ДЕКОДЕР VLC (DC/AC) — СИНХРОНИЗИРОВАН С entropy.py
# ============================================================

def decode_dc(bitstream, pos):
    for cat, code in DC_HUFF.items():
        if bitstream.startswith(code, pos):
            pos += len(code)

            if cat == 0:
                return 0, pos

            bits = bitstream[pos:pos+cat]
            pos += cat

            if bits[0] == '1':
                return int(bits, 2), pos
            else:
                return int(bits, 2) - (1 << cat) + 1, pos

    raise ValueError("Ошибка декодирования DC")


def decode_ac(bitstream, pos):
    rle = []

    while True:
        # EOB
        if bitstream.startswith(AC_HUFF[(0,0)], pos):
            pos += len(AC_HUFF[(0,0)])
            rle.append((0,0))
            break

        # ZRL
        if bitstream.startswith(AC_HUFF[(15,0)], pos):
            pos += len(AC_HUFF[(15,0)])
            rle.append((15,0))
            continue

        found = False
        for (run, cat), code in AC_HUFF.items():
            if (run, cat) in [(0,0), (15,0)]:
                continue

            if bitstream.startswith(code, pos):
                pos += len(code)
                bits = bitstream[pos:pos+cat]
                pos += cat

                if bits[0] == '1':
                    val = int(bits, 2)
                else:
                    val = int(bits, 2) - (1 << cat) + 1

                rle.append((run, val))
                found = True
                break

        if not found:
            raise ValueError("Ошибка декодирования AC")

    return rle, pos


# ============================================================
# 3. КОДИРОВАНИЕ PNG → MYJPEG
# ============================================================

def encode_to_myjpeg(input_png, output_myjpeg, quality=50):
    img = Image.open(input_png).convert("YCbCr")
    ycbcr = np.array(img)
    height, width = ycbcr.shape[:2]
    Y = ycbcr[:, :, 0]

    Q50 = [
        [16,11,10,16,24,40,51,61],
        [12,12,14,19,26,58,60,55],
        [14,13,16,24,40,57,69,56],
        [14,17,22,29,51,87,80,62],
        [18,22,37,56,68,109,103,77],
        [24,35,55,64,81,104,113,92],
        [49,64,78,87,103,121,120,101],
        [72,92,95,98,112,100,103,99]
    ]

    Q = scale_quant_table(Q50, quality)

    bitstream = ""
    prev_dc = 0

    for i in range(0, height, 8):
        for j in range(0, width, 8):
            block = Y[i:i+8, j:j+8]
            if block.shape != (8,8):
                continue

            block = block - 128
            dct = dct_block(block)
            q = np.round(dct / Q).astype(int)
            zz = zigzag(q)

            diff = zz[0] - prev_dc
            prev_dc = zz[0]
            bitstream += encode_dc(diff)
            

            rle = rle_encode(zz[1:])
            bitstream += encode_ac(rle)


    write_myjpeg(output_myjpeg, width, height, Q, bitstream)
    print(f"[encode] Готово: {output_myjpeg}")


# ============================================================
# 4. ДЕКОДИРОВАНИЕ MYJPEG → PNG
# ============================================================

def decode_from_myjpeg(input_myjpeg, output_png):
    width, height, Q, bitstream = read_myjpeg(input_myjpeg)

    pos = 0
    blocks = []
    prev_dc = 0

    total_blocks = (width // 8) * (height // 8)

    for _ in range(total_blocks):
        diff, pos = decode_dc(bitstream, pos)
        dc = prev_dc + diff
        prev_dc = dc

        rle, pos = decode_ac(bitstream, pos)
        ac = rle_decode(rle)

        zz = [dc] + ac
        block = inverse_zigzag(zz, 8, 8)
        block = np.array(block) * Q
        block = idct_block_8x8(block) + 128
        block = np.clip(block, 0, 255).astype(np.uint8)

        blocks.append(block)

    img = np.zeros((height, width), dtype=np.uint8)
    idx = 0
    for i in range(0, height, 8):
        for j in range(0, width, 8):
            img[i:i+8, j:j+8] = blocks[idx]
            idx += 1

    Image.fromarray(img).save(output_png)
    print(f"[decode] Готово: {output_png}")
