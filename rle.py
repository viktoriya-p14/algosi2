# rle.py

def rle_encode(ac):
    """
    JPEG RLE для AC коэффициентов.
    Важно: таблица AC_HUFF содержит только (15,0),
    поэтому запрещаем пары (15,cat>0).
    """
    result = []
    zeros = 0

    for v in ac:
        if v == 0:
            zeros += 1

            # каждые 16 нулей → ZRL
            if zeros == 16:
                result.append((15, 0))
                zeros = 0

        else:
            # если нулей больше 16 — разбиваем на ZRL
            while zeros > 16:
                result.append((15, 0))
                zeros -= 16

            # КРИТИЧЕСКОЕ:
            # если ровно 15 нулей перед ненулём — тоже ZRL
            if zeros == 15:
                result.append((15, 0))  # ZRL
                zeros = 0
                result.append((0, v))   # значение после ZRL
            else:
                result.append((zeros, v))
                zeros = 0

    # если в конце остались нули → EOB
    if zeros > 0:
        result.append((0, 0))

    return result


def rle_decode(pairs):
    """
    Обратное RLE для AC коэффициентов.
    """
    ac = []

    for run, value in pairs:
        # EOB
        if (run, value) == (0, 0):
            while len(ac) < 63:
                ac.append(0)
            break

        # ZRL
        if (run, value) == (15, 0):
            ac.extend([0] * 16)
            continue

        # обычная пара
        ac.extend([0] * run)
        ac.append(value)

    # добиваем нулями до 63
    while len(ac) < 63:
        ac.append(0)

    return ac
