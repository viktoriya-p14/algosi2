def scale_quant_table(Q, Quality):
    """
    Масштабирование таблицы квантования под уровень качества JPEG.
    Q — исходная таблица 8x8
    Quality — число от 1 до 100
    """

    if Quality < 1:
        Quality = 1
    if Quality > 100:
        Quality = 100

    # вычисляем S
    if Quality < 50:
        S = 5000 / Quality
    else:
        S = 200 - 2 * Quality

    # масштабируем таблицу
    new_Q = []
    for row in Q:
        new_row = []
        for q in row:
            val = int((q * S + 50) // 100)  # JPEG rounding
            if val < 1:
                val = 1
            if val > 255:
                val = 255
            new_row.append(val)
        new_Q.append(new_row)

    return new_Q
