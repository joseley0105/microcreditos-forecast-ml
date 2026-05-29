import numpy as np
from sklearn.metrics import mean_absolute_error


def mase(y_true, y_pred):

    naive = np.mean(np.abs(np.diff(y_true)))

    error = mean_absolute_error(y_true, y_pred)

    return error / naive