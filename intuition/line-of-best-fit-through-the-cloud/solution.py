import numpy as np

def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    return (xs @ ys)/(np.sum(xs**2))
