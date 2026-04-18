# zigzag.py

def zigzag_square(mat):
    """
    Зигзаг-обход квадратной матрицы NxN.
    Используется в тестах.
    """
    N = len(mat)
    result = []

    for s in range(2 * N - 1):
        if s % 2 == 0:
            for i in range(s, -1, -1):
                j = s - i
                if 0 <= i < N and 0 <= j < N:
                    result.append(mat[i][j])
        else:
            for j in range(s, -1, -1):
                i = s - j
                if 0 <= i < N and 0 <= j < N:
                    result.append(mat[i][j])

    return result


def zigzag_rect(mat):
    """
    Зигзаг-обход прямоугольной матрицы N×M.
    Используется в тестах.
    """
    N = len(mat)
    M = len(mat[0])
    result = []

    for s in range(N + M - 1):
        if s % 2 == 0:
            for i in range(s, -1, -1):
                j = s - i
                if 0 <= i < N and 0 <= j < M:
                    result.append(mat[i][j])
        else:
            for j in range(s, -1, -1):
                i = s - j
                if 0 <= i < N and 0 <= j < M:
                    result.append(mat[i][j])

    return result


# ================================
# ⭐ ПРАВИЛЬНЫЙ JPEG ZIGZAG (универсальный)
# ================================
def zigzag(mat):
    """
    Правильный JPEG-совместимый зигзаг для матриц NxM.
    Полностью соответствует ITU-T81.
    """
    N = len(mat)
    M = len(mat[0])
    result = []

    for s in range(N + M - 1):

        # чётная диагональ — вверх
        if s % 2 == 0:
            i = min(s, N - 1)
            j = s - i
            while i >= 0 and j < M:
                result.append(mat[i][j])
                i -= 1
                j += 1

        # нечётная диагональ — вниз
        else:
            j = min(s, M - 1)
            i = s - j
            while j >= 0 and i < N:
                result.append(mat[i][j])
                i += 1
                j -= 1

    return result


# ================================
# ⭐ ОБРАТНЫЙ JPEG ZIGZAG
# ================================
def inverse_zigzag(arr, N=8, M=8):
    """
    Восстановление матрицы NxM из списка arr (зигзаг).
    Полностью совместимо с zigzag().
    """
    mat = [[0] * M for _ in range(N)]
    idx = 0

    for s in range(N + M - 1):

        if s % 2 == 0:
            i = min(s, N - 1)
            j = s - i
            while i >= 0 and j < M:
                mat[i][j] = arr[idx]
                idx += 1
                i -= 1
                j += 1

        else:
            j = min(s, M - 1)
            i = s - j
            while j >= 0 and i < N:
                mat[i][j] = arr[idx]
                idx += 1
                i += 1
                j -= 1

    return mat
