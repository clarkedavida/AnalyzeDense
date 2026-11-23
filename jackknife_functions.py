# 
# jackknife_functions.py                                                               
# 
# J. Goswami 
# 

import numpy as np

def jackknife_stats(pseudo_values):
    """
    Calculate jackknife mean and standard error from delete-one/delete-block estimates.
    """
    pseudo_values = np.asarray(pseudo_values, dtype=float)
    N = len(pseudo_values)
    if N <= 1:
        raise ValueError("Need at least two jackknife samples.")
    jackknife_mean = np.mean(pseudo_values)
    diffs = pseudo_values - jackknife_mean
    jackknife_se = np.sqrt((N - 1) / N * np.sum(diffs**2))
    return jackknife_mean, jackknife_se

def block_jackknife_estimate(data, formula, num_blocks, **params):
    """
    Performs block Jackknife resampling or the usual delete-1 Jackknife, depending on the number of blocks specified.

    Parameters:
    - data: A dictionary of arrays, where each key is a variable name and each value is the data array for that variable.
    - formula: A string representing the formula to evaluate. Variables in the formula should match keys in the data dictionary.
    - num_blocks: The number of blocks to divide the data into. If num_blocks is 1, performs the usual delete-1 Jackknife.
    - params: Additional parameters required for the formula, passed as keyword arguments.

    Returns:
    A tuple containing the estimates for each block, the original estimate, block Jackknife mean, and block Jackknife variance.
    """
    N = len(next(iter(data.values())))  # Assuming all arrays are the same length
    estimates = []

    # Calculate original estimate
    original_context = {name: np.mean(values) for name, values in data.items()}
    original_context.update(params)
    original_estimate = eval(formula, {}, original_context)

    if num_blocks == 1:
        # Perform usual delete-1 Jackknife resampling
        for i in range(N):
            jackknife_context = {name: np.mean(np.delete(values, i)) for name, values in data.items()}
            jackknife_context.update(params)
            estimate = eval(formula, {}, jackknife_context)
            estimates.append(estimate)
    else:
        # Calculate the size of each block for block jackknife
        block_size = int(np.ceil(N / num_blocks))

        # Perform block Jackknife resampling
        for block in range(num_blocks):
            start = block * block_size
            end = min(start + block_size, N)  # Ensure we don't go past the end of the data
            block_context = {
                name: np.mean(np.delete(values, np.s_[start:end])) for name, values in data.items()
            }
            block_context.update(params)
            estimate = eval(formula, {}, block_context)
            estimates.append(estimate)

    jackknife_mean = np.mean(estimates)
    jackknife_variance = (len(estimates) - 1) * np.sum((np.array(estimates) - jackknife_mean) ** 2) / len(estimates)

    return np.array(estimates), original_estimate, jackknife_mean, jackknife_variance

