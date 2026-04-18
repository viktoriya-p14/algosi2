import numpy as np

def split_into_blocks_8x8(arr):
    """
    Разбивает изображение на блоки 8x8.
    Возвращает список блоков и обрезанный размер (h, w).
    """
    h, w = arr.shape[:2]

    # Обрезаем изображение до кратного 8 размера
    h_cut = h - (h % 8)
    w_cut = w - (w % 8)
    arr = arr[:h_cut, :w_cut]

    blocks = []
    for i in range(0, h_cut, 8):
        for j in range(0, w_cut, 8):
            block = arr[i:i+8, j:j+8]
            blocks.append(block)

    return blocks, (h_cut, w_cut)
import numpy as np
import math

def dct_block_8x8(block):
    """
    Примитивное вычисление ДКП для блока 8x8.
    Возвращает матрицу 8x8 коэффициентов.
    """
    block = block.astype(float)

    N = 8
    result = np.zeros((N, N))

    for u in range(N):
        for v in range(N):

            sum_val = 0.0

            for x in range(N):
                for y in range(N):
                    sum_val += (
                        block[x, y] *
                        math.cos((2*x + 1) * u * math.pi / (2*N)) *
                        math.cos((2*y + 1) * v * math.pi / (2*N))
                    )

            cu = 1 / math.sqrt(2) if u == 0 else 1
            cv = 1 / math.sqrt(2) if v == 0 else 1

            result[u, v] = 0.25 * cu * cv * sum_val

    return result

def dct_block(block):
    """
    Примитивное ДКП для блока произвольного размера NxM.
    Возвращает матрицу коэффициентов того же размера.
    """
    block = block.astype(float)

    N, M = block.shape
    result = np.zeros((N, M))

    for u in range(N):
        for v in range(M):

            sum_val = 0.0

            for x in range(N):
                for y in range(M):
                    sum_val += (
                        block[x, y] *
                        math.cos((2*x + 1) * u * math.pi / (2*N)) *
                        math.cos((2*y + 1) * v * math.pi / (2*M))
                    )

            cu = 1 / math.sqrt(2) if u == 0 else 1
            cv = 1 / math.sqrt(2) if v == 0 else 1

            result[u, v] = 0.25 * cu * cv * sum_val

    return result
def idct_block_8x8(coeffs):
    """
    Обратное ДКП для блока 8x8.
    Возвращает восстановленный блок 8x8.
    """
    coeffs = coeffs.astype(float)

    N = 8
    result = np.zeros((N, N))

    for x in range(N):
        for y in range(N):

            sum_val = 0.0

            for u in range(N):
                for v in range(N):

                    cu = 1 / math.sqrt(2) if u == 0 else 1
                    cv = 1 / math.sqrt(2) if v == 0 else 1

                    sum_val += (
                        cu * cv *
                        coeffs[u, v] *
                        math.cos((2*x + 1) * u * math.pi / (2*N)) *
                        math.cos((2*y + 1) * v * math.pi / (2*N))
                    )

            result[x, y] = 0.25 * sum_val

    return result
def idct_block(coeffs):
    """
    Обратное ДКП для блока произвольного размера NxM.
    """
    coeffs = coeffs.astype(float)

    N, M = coeffs.shape
    result = np.zeros((N, M))

    for x in range(N):
        for y in range(M):

            sum_val = 0.0

            for u in range(N):
                for v in range(M):

                    cu = 1 / math.sqrt(2) if u == 0 else 1
                    cv = 1 / math.sqrt(2) if v == 0 else 1

                    sum_val += (
                        cu * cv *
                        coeffs[u, v] *
                        math.cos((2*x + 1) * u * math.pi / (2*N)) *
                        math.cos((2*y + 1) * v * math.pi / (2*M))
                    )

            result[x, y] = 0.25 * sum_val

    return result
def dct_matrix(N):
    """
    Создаёт матрицу D размера NxN для ДКП-II.
    """
    D = np.zeros((N, N))
    for u in range(N):
        for x in range(N):
            alpha = math.sqrt(1/N) if u == 0 else math.sqrt(2/N)
            D[u, x] = alpha * math.cos((math.pi * (2*x + 1) * u) / (2*N))
    return D
def dct_matrix_transform(block):
    """
    Прямое ДКП через матричное умножение: C = D * block * D^T
    """
    block = block.astype(float)
    N, M = block.shape

    Dn = dct_matrix(N)
    Dm = dct_matrix(M)

    return Dn @ block @ Dm.T
def idct_matrix_transform(coeffs):
    """
    Обратное ДКП через матричное умножение: block = D^T * C * D
    """
    coeffs = coeffs.astype(float)
    N, M = coeffs.shape

    Dn = dct_matrix(N)
    Dm = dct_matrix(M)

    return Dn.T @ coeffs @ Dm
def quantize_block(coeffs, qmatrix):
    """
    Квантование коэффициентов ДКП.
    c_q[i,j] = round(c[i,j] / q[i,j])
    """
    coeffs = coeffs.astype(float)
    qmatrix = qmatrix.astype(float)
    return np.round(coeffs / qmatrix).astype(int)

def dequantize_block(cq, qmatrix):
    """
    Обратное квантование (нормализация).
    c[i,j] = c_q[i,j] * q[i,j]
    """
    cq = cq.astype(float)
    qmatrix = qmatrix.astype(float)
    return cq * qmatrix
