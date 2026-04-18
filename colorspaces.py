import numpy as np
from PIL import Image
import struct


# ============================
#  RGB → YCbCr
# ============================
def rgb_to_ycbcr(img):
    arr = np.array(img).astype(np.float32)

    R = arr[:, :, 0]
    G = arr[:, :, 1]
    B = arr[:, :, 2]

    Y  = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B

    ycbcr = np.stack([Y, Cb, Cr], axis=2)
    return ycbcr.astype(np.uint8)


# ============================
#  YCbCr → RGB
# ============================
def ycbcr_to_rgb(arr):
    arr = arr.astype(np.float32)

    Y  = arr[:, :, 0]
    Cb = arr[:, :, 1] - 128
    Cr = arr[:, :, 2] - 128

    R = Y + 1.402 * Cr
    G = Y - 0.344136 * Cb - 0.714136 * Cr
    B = Y + 1.772 * Cb

    rgb = np.stack([R, G, B], axis=2)
    rgb = np.clip(rgb, 0, 255)
    return rgb.astype(np.uint8)


# ============================
#  Сохранение RAW
# ============================
def save_raw(path, img_array, img_type, color_space):
    """
    img_type:
        1 = BW
        2 = Gray
        3 = RGB

    color_space:
        0 = RGB
        1 = YCbCr
    """

    height, width = img_array.shape[:2]

    with open(path, "wb") as f:
        # Заголовок: тип (1 байт), ширина (2), высота (2), цветовое пространство (1)
        header = struct.pack("<BHHB", img_type, width, height, color_space)
        f.write(header)

        # Пиксели
        f.write(img_array.astype(np.uint8).tobytes())


# ============================
#  Загрузка RAW
# ============================
def load_raw(path):
    with open(path, "rb") as f:
        header = f.read(6)
        img_type, width, height, color_space = struct.unpack("<BHHB", header)

        # Определяем количество каналов
        if img_type in (1, 2):
            channels = 1
        else:
            channels = 3

        pixel_data = f.read()
        img = np.frombuffer(pixel_data, dtype=np.uint8)

        if channels == 1:
            img = img.reshape((height, width))
        else:
            img = img.reshape((height, width, 3))

        return img, img_type, color_space
def downsample_2(arr):
    """
    Даунсемплинг с коэффициентом 2:
    берём каждый второй пиксель по обеим осям.
    """
    return arr[::2, ::2]
def upsample_2(arr):
    """
    Апсемплинг x2 методом повторения пикселей (nearest neighbor).
    """
    h, w = arr.shape[:2]

    if arr.ndim == 2:
        up = np.zeros((h * 2, w * 2), dtype=arr.dtype)
        up[::2, ::2] = arr
        up[1::2, ::2] = arr
        up[::2, 1::2] = arr
        up[1::2, 1::2] = arr
    else:
        up = np.zeros((h * 2, w * 2, arr.shape[2]), dtype=arr.dtype)
        up[::2, ::2, :] = arr
        up[1::2, ::2, :] = arr
        up[::2, 1::2, :] = arr
        up[1::2, 1::2, :] = arr

    return up
def lerp(x1, y1, x2, y2, x):
    """
    Линейная интерполяция между двумя точками.
    Возвращает значение в точке x.
    """
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

def linear_spline(xs, ys, x):
    """
    Линейный сплайн.
    xs — список узлов по X
    ys — список значений в узлах
    x — точка, в которой нужно вычислить значение
    """
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            return lerp(xs[i], ys[i], xs[i + 1], ys[i + 1], x)
    return None
def bilinear(x1, x2, y1, y2, z11, z12, z21, z22, x, y):
    """
    Билинейная интерполяция.
    Возвращает значение в точке (x, y).
    """
    a = (x - x1) / (x2 - x1)
    b = (y - y1) / (y2 - y1)

    return (
        z11 * (1 - a) * (1 - b) +
        z21 * a * (1 - b) +
        z12 * (1 - a) * b +
        z22 * a * b
    )


import numpy as np

def resize_image(img, new_h, new_w):
    """
    Масштабирование изображения до размера new_h x new_w
    с использованием билинейной интерполяции.
    Работает и для grayscale, и для RGB.
    """

    arr = np.array(img).astype(float)

    old_h, old_w = arr.shape[:2]

    # Создаём выходной массив
    if arr.ndim == 2:          # grayscale
        out = np.zeros((new_h, new_w))
        channels = 1
    else:                      # RGB
        out = np.zeros((new_h, new_w, 3))
        channels = 3

    # Масштабные коэффициенты
    scale_y = old_h / new_h
    scale_x = old_w / new_w

    for i in range(new_h):
        for j in range(new_w):

            # Координаты в исходном изображении
            y = i * scale_y
            x = j * scale_x

            y1 = int(np.floor(y))
            x1 = int(np.floor(x))
            y2 = min(y1 + 1, old_h - 1)
            x2 = min(x1 + 1, old_w - 1)

            dy = y - y1
            dx = x - x1

            if channels == 1:
                # Билинейная интерполяция для grayscale
                out[i, j] = (
                    arr[y1, x1] * (1 - dx) * (1 - dy) +
                    arr[y1, x2] * dx * (1 - dy) +
                    arr[y2, x1] * (1 - dx) * dy +
                    arr[y2, x2] * dx * dy
                )
            else:
                # Билинейная интерполяция для RGB
                for c in range(3):
                    out[i, j, c] = (
                        arr[y1, x1, c] * (1 - dx) * (1 - dy) +
                        arr[y1, x2, c] * dx * (1 - dy) +
                        arr[y2, x1, c] * (1 - dx) * dy +
                        arr[y2, x2, c] * dx * dy
                    )

    return out.astype(np.uint8)
