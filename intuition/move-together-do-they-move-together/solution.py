import numpy as np

def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    xs = np.array(xs)
    ys = np.array(ys)
    return (np.mean(xs*ys) - np.mean(xs)*np.mean(ys))/(np.var(xs, ddof = 0)*np.var(ys, ddof = 0))**0.5
