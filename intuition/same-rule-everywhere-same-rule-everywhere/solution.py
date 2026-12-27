def blur(row):
    # row: pixel brightnesses, left to right
    # return one value per pixel that has both neighbours
    # (len(row) - 2 of them)
    n = len(row)
    row_f = []
    for idx in range(1,n - 1):
        row_f.append((row[idx - 1] + row[idx] + row[idx + 1])/3)
    return row_f