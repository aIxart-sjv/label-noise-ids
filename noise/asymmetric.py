import numpy as np


def asymmetric_noise(y, noise_rate, transition_map):
    """
    Applies asymmetric label noise using transition map.

    Parameters:
    y : numpy array
    noise_rate : float
    transition_map : dict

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

        original_class = y[idx]

        if original_class in transition_map:
            y_noisy[idx] = transition_map[original_class]

    return y_noisy