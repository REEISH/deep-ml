import numpy as np

def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    forecast = np.asarray(forecast)
    actual = np.asarray(actual)
    return np.mean((forecast  - actual)**2)

