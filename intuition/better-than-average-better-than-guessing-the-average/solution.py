import numpy as np

def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    actual = np.array(actual)
    predicted = np.array(predicted)
    return 1 - np.mean((actual - predicted)**2)/np.var(actual, ddof = 0)
