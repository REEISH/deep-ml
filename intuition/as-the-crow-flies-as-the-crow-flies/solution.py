import numpy as np

def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    a = np.asarray(a, dtype = float)
    b = np.asarray(b, dtype = float)
    return np.sqrt(np.sum((a - b)**2))