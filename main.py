from PIL import Image
import os

from colorspaces import (
    rgb_to_ycbcr,
    ycbcr_to_rgb,
    save_raw,
    load_raw
)

if __name__ == "__main__":

    # ============================================================
    # 1. ЗАГРУЗКА ИСХОДНОГО ИЗОБРАЖЕНИЯ
    # ============================================================
    img = Image.open("color.png")

    # ============================================================
    # 2. СОБСТВЕННЫЙ RAW-ФОРМАТ (1/3 байта на пиксель + метаданные)
    #    ЧАСТЬ ЗАДАНИЯ №1
    # ============================================================

    # 2.1 Оттенки серого
    gray = img.convert("L")
    gray.save("gray.png")

    # 2.2 Чёрно-белое без дизеринга
    bw_no_dither = gray.point(lambda c: round(c / 255) * 255)
    bw_no_dither.save("bw_no_dither.png")

    # 2.3 Чёрно-белое с дизерингом
    bw_dither = img.convert("1")
    bw_dither.save("bw_dither.png")

    print("Готово: gray.png, bw_no_dither.png, bw_dither.png")

    # 2.4 Сохранение в собственный RAW (старый формат)
    def save_raw_old(image, filename, img_type):
        w, h = image.size
        pixels = image.tobytes()

        with open(filename, "wb") as f:
            f.write(img_type.encode("ascii"))   # тип
            f.write(w.to_bytes(4, "little"))    # ширина
            f.write(h.to_bytes(4, "little"))    # высота
            f.write(pixels)                     # пиксели

        print(f"RAW сохранён: {filename}")

    # Сохраняем
    save_raw_old(img, "color_old.raw", "RGB")
    save_raw_old(gray, "gray_old.raw", "GRAY")
    save_raw_old(bw_no_dither, "bw_no_dither_old.raw", "GRAY")
    save_raw_old(bw_dither, "bw_dither_old.raw", "GRAY")

    # ============================================================
    # 3. СРАВНЕНИЕ PNG vs RAW (старый формат)
    # ============================================================

    files_old = [
        ("color.png", "color_old.raw"),
        ("gray.png", "gray_old.raw"),
        ("bw_no_dither.png", "bw_no_dither_old.raw"),
        ("bw_dither.png", "bw_dither_old.raw")
    ]

    print("\nСравнение размеров (старый RAW):")
    print("-" * 50)

    for png, raw in files_old:
        size_png = os.path.getsize(png)
        size_raw = os.path.getsize(raw)
        K = size_raw / size_png

        print(f"{png}: {size_png} байт")
        print(f"{raw}: {size_raw} байт")
        print(f"K = {K:.2f}")
        print("-" * 50)

    # ============================================================
    # 4. RGB → YCbCr → RAW (НОВЫЙ ФОРМАТ)
    # ============================================================

    ycbcr = rgb_to_ycbcr(img)

    save_raw("color_ycbcr.raw", ycbcr, img_type=3, color_space=1)

    # ============================================================
    # 5. ЗАГРУЗКА RAW И ВОССТАНОВЛЕНИЕ
    # ============================================================

    restored, t, cs = load_raw("color_ycbcr.raw")
    print("RAW загружен. Тип:", t, "Цветовое пространство:", cs)

    if cs == 1:
        restored_rgb = ycbcr_to_rgb(restored)
    else:
        restored_rgb = restored

    Image.fromarray(restored_rgb).save("raw_restored.png")
    print("Готово: raw_restored.png создан")

    # ============================================================
    # 6. СРАВНЕНИЕ PNG vs RAW (НОВЫЙ ФОРМАТ)
    # ============================================================

    print("\nСравнение размеров (новый RAW):")
    print("-" * 50)

    size_png = os.path.getsize("color.png")
    size_raw = os.path.getsize("color_ycbcr.raw")
    K = size_raw / size_png

    print(f"color.png: {size_png} байт")
    print(f"color_ycbcr.raw: {size_raw} байт")
    print(f"K = {K:.2f}")
    print("-" * 50)

import numpy as np
from colorspaces import downsample_2, upsample_2

print("\n=== Downsampling / Upsampling ===")

# Загружаем изображение как массив
arr = np.array(Image.open("color.png"))

# Даунсемплинг ×2
down = downsample_2(arr)
Image.fromarray(down).save("downsampled.png")
print("downsampled.png создан")

# Апсемплинг ×2
up = upsample_2(down)
Image.fromarray(up).save("upsampled.png")
print("upsampled.png создан")

from colorspaces import lerp

print("\n=== Linear interpolation ===")
print("lerp(0, 10, 10, 20, 5) =", lerp(0, 10, 10, 20, 5))

from colorspaces import linear_spline

print("\n=== Linear spline ===")

xs = [0, 10, 20]
ys = [10, 20, 5]

print("spline(5)  =", linear_spline(xs, ys, 5))   # между 0 и 10
print("spline(15) =", linear_spline(xs, ys, 15))  # между 10 и 20

from colorspaces import bilinear

print("\n=== Bilinear interpolation ===")

# Пример: квадрат 0..10 по X и Y
x1, x2 = 0, 10
y1, y2 = 0, 10

# Значения в углах
z11 = 10   # (0,0)
z12 = 20   # (0,10)
z21 = 30   # (10,0)
z22 = 40   # (10,10)

print("bilinear(5,5) =", bilinear(x1, x2, y1, y2, z11, z12, z21, z22, 5, 5))


from dct import split_into_blocks_8x8

print("\n=== DCT: split into 8x8 blocks ===")

arr = np.array(Image.open("color.png"))
blocks, (h_cut, w_cut) = split_into_blocks_8x8(arr)

print("Обрезанный размер:", h_cut, "x", w_cut)
print("Количество блоков:", len(blocks))
print("Размер первого блока:", blocks[0].shape)

from dct import dct_block_8x8

print("\n=== DCT: primitive 8x8 ===")

# Берём первый блок из предыдущего шага
first_block = blocks[0]

# Если изображение цветное — берём один канал
if first_block.ndim == 3:
    first_block = first_block[:, :, 0]

dct_coeffs = dct_block_8x8(first_block)

print("DCT shape:", dct_coeffs.shape)
print("DCT[0,0] =", dct_coeffs[0,0])
print("DCT[1,1] =", dct_coeffs[1,1])

from dct import dct_block

print("\n=== DCT: arbitrary block NxM ===")

# Возьмём первый блок 8x8 и обрежем до 5x7
test_block = first_block[:5, :7]

dct_any = dct_block(test_block)

print("Размер входного блока:", test_block.shape)
print("Размер результата:", dct_any.shape)
print("Пример коэффициента:", dct_any[0,0])
from dct import idct_block_8x8

print("\n=== IDCT: restore 8x8 block ===")

# Берём тот же блок, что и раньше
orig = first_block[:, :, 0] if first_block.ndim == 3 else first_block

# Считаем DCT
coeffs = dct_block_8x8(orig)

# Восстанавливаем
restored = idct_block_8x8(coeffs)

print("Исходный блок (первые 3 значения):", orig.flatten()[:3])
print("Восстановленный (первые 3 значения):", restored.flatten()[:3])
print("Разница:", np.abs(orig - restored).mean())
from dct import dct_matrix_transform, idct_matrix_transform

print("\n=== DCT: matrix-based ===")

# Берём тот же блок
orig = first_block[:, :, 0] if first_block.ndim == 3 else first_block

# Прямое ДКП
C = dct_matrix_transform(orig)

# Обратное ДКП
restored = idct_matrix_transform(C)

print("Исходные первые 3 значения:", orig.flatten()[:3])
print("Восстановленные первые 3 значения:", restored.flatten()[:3])
print("Разница:", np.abs(orig - restored).mean())

from dct import quantize_block, dequantize_block

print("\n=== DCT: quantization & dequantization ===")

# Простая матрица квантования 8x8
Q = np.ones((8, 8)) * 10

# Квантование
Cq = quantize_block(C, Q)

# Обратное квантование
C_restored = dequantize_block(Cq, Q)

print("Оригинал:", C[0, :4])
print("Квантованные:", Cq[0, :4])
print("После обратного квантования:", C_restored[0, :4])
print("Средняя ошибка:", np.abs(C - C_restored).mean())


from colorspaces import resize_image

print("\n=== Resize test ===")

img = Image.open("color.png")

resized = resize_image(img, 300, 500)
Image.fromarray(resized).save("resized_300x500.png")

print("resized_300x500.png создан")


from zigzag import zigzag_square, zigzag_rect

print("\n=== Zigzag test ===")

mat1 = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
]

print("Квадратная 3x3:", zigzag_square(mat1))

mat2 = [
    [1, 2, 3, 4],
    [5, 6, 7, 8]
]

print("Прямоугольная 2x4:", zigzag_rect(mat2))

from entropy import dc_difference, rle_ac

print("\n=== DC difference test ===")
dc = [100, 105, 103, 103, 120]
print("DC:", dc)
print("Diff:", dc_difference(dc))

print("\n=== RLE AC test ===")
ac = [0,0,0,5,0,0,3,0,0,0,0,0,0,0,0,0,0,0,7] + [0]*44
print("AC RLE:", rle_ac(ac))


from entropy import encode_dc, encode_ac

print("\n=== VLC DC test ===")
print(encode_dc(5))
print(encode_dc(-3))
print(encode_dc(0))

print("\n=== VLC AC test ===")
ac_rle = [(3,5),(2,3),(11,7),(15,0),(15,0),(0,0)]
print(encode_ac(ac_rle))

from quantization import scale_quant_table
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

print("\n=== Quality test ===")
Q20 = scale_quant_table(Q50, 20)
for row in Q20:
    print(row)




from PIL import Image
import numpy as np

from quantization import scale_quant_table
from zigzag import zigzag, inverse_zigzag
from rle import rle_encode, rle_decode
from entropy import encode_dc, encode_ac, DC_HUFF, AC_HUFF
from myjpeg import write_myjpeg, read_myjpeg



print("\n=== JPEG Lena test ===")

# 1) Загружаем Lena
img = Image.open("lena.png").convert("YCbCr")
ycbcr = np.array(img)

height, width = ycbcr.shape[:2]
Y = ycbcr[:, :, 0]

# 2) Разбиваем на блоки
blocks = []
for i in range(0, height, 8):
    for j in range(0, width, 8):
        block = Y[i:i+8, j:j+8]
        if block.shape == (8, 8):
            blocks.append(block - 128)

# 3) Квант таблица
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

Q = scale_quant_table(Q50, 50)

# 4) Сжатие
bitstream = ""
prev_dc = 0

for block in blocks:
    dct = dct_block(block)
    q = np.round(dct / Q).astype(int)
    zz = zigzag(q)

    diff = zz[0] - prev_dc
    prev_dc = zz[0]
    bitstream += encode_dc(diff)

    rle = rle_encode(zz[1:])
    bitstream += encode_ac(rle)

from myjpeg import encode_to_myjpeg, decode_from_myjpeg

encode_to_myjpeg("lena.png", "lena.myjpeg")
decode_from_myjpeg("lena.myjpeg", "lena_restored.png")













