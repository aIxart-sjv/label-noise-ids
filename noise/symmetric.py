import numpy as np


def symmetric_noise(y, noise_rate, num_classes):
    """
    Applies symmetric label noise.

    Parameters:
    y : numpy array
    noise_rate : float
    num_classes : int

    Returns:
    noisy labels
    """

    y_noisy = y.copy()

    n_samples = len(y)
    n_noisy = int(noise_rate * n_samples)

    noisy_indices = np.random.choice(
        n_samples,
        n_noisy,
        replace=False
    )

    for idx in noisy_indices:

        current_class = y[idx]

        possible_classes = list(range(num_classes))
        possible_classes.remove(current_class)

        new_class = np.random.choice(possible_classes)

        y_noisy[idx] = new_class

    return y_noisy