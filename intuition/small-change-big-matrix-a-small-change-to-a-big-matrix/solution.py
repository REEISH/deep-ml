import numpy as np

def compress(change):
    # change: a list of rows, every row the same pattern times some amount
    # return [column, row] with change[i][j] == column[i] * row[j]
    change = np.asarray(change, dtype=float)
    idx, jdx = np.unravel_index(np.argmax(change), change.shape)
    if change[idx, jdx] == 0:
        return [np.zeros(change.shape[1]).tolist(),np.zeros(change.shape[0]).tolist()]
    column = change[:,jdx]/change[idx][jdx]
    return [column.tolist(), change[idx, :].tolist()]
