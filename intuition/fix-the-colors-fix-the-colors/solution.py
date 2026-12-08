import numpy as np

def fix(photo):
    # photo: the camera's photo, a numpy array of shape (13, 16, 3): each pixel's red, green and blue, from 0 to 255
    # photo[y, x] is one pixel, photo[:, :, 0] all the reds
    # return the photo with the light's colour taken out, as bright as it was, the same shape
    arr = np.asarray(photo)
    img = arr.astype(np.float64)
    channel_means = img.mean(axis=(0, 1))
    overall_mean = channel_means.mean()
    scales = np.where(channel_means > 0, overall_mean / channel_means, 1.0)
    corrected = np.clip(img * scales, 0, 255)
    if np.issubdtype(arr.dtype, np.integer):
        return np.rint(corrected).astype(arr.dtype)
    return corrected