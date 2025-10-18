"""
Machine Learning HW3 - Sequential Estimator
This module implements sequential (online) estimation of mean and variance
using Welford's algorithm for numerical stability.
"""

from HW3_1Random_dataGen import univariate_gaussian_data_generator


def sequential_estimation(m, s, threshold=1e-3):
    """
    Sequentially estimates the mean and variance of a Gaussian distribution
    by generating data points one at a time and updating estimates online.

    Uses Welford's algorithm for numerically stable computation of variance:
    - mean_n = mean_(n-1) + (x_n - mean_(n-1)) / n
    - M2_n = M2_(n-1) + (x_n - mean_(n-1)) * (x_n - mean_n)
    - variance_n = M2_n / n

    The process continues until both mean and variance converge
    (changes are below the threshold).

    Input:
        m (float): True mean of the Gaussian distribution N(m, s)
        s (float): True variance of the Gaussian distribution N(m, s)
        threshold (float): Convergence threshold for mean and variance changes
                          Default is 1e-3 (0.001)

    Output:
        None (prints results to console)
        Prints for each iteration:
        - The newly generated data point
        - Current estimate of mean
        - Current estimate of variance
        - Change in mean and variance from previous iteration

    Algorithm:
        1. Initialize n=0, mean=0, M2=0 (M2 is sum of squared deviations)
        2. Generate a new data point from N(m, s)
        3. Update mean using: mean_new = mean_old + (x - mean_old) / n
        4. Update M2 using: M2_new = M2_old + (x - mean_old) * (x - mean_new)
        5. Calculate variance as: variance = M2 / n
        6. Check convergence: if |delta_mean| < threshold and |delta_var| < threshold, stop
        7. Otherwise, go to step 2

    Example:
        >>> sequential_estimation(3.0, 5.0)
        Data point source function: N(3.0, 5.0)

        Add data point: 1.220492527761238
        Mean = 1.220492527761238 Variance = 0.0
        ...
        (continues until convergence)
    """
    n = 0  # Counter for number of data points
    mean = 0  # Running mean estimate
    M2 = 0  # Running sum of squared deviations from mean
    previous_mean = float('inf')  # Previous mean for convergence check
    previous_variance = float('inf')  # Previous variance for convergence check

    print("Data point source function: N({}, {})".format(m, s))
    print()

    while True:
        # Increment counter (Welford's algorithm uses 1-based indexing)
        n += 1

        # Generate a new data point from N(m, s)
        x = univariate_gaussian_data_generator(m, s)

        # Welford's algorithm for online mean and variance computation
        # Step 1: Compute delta = x - mean_old
        delta = x - mean  # Difference between new point and old mean

        # Step 2: Update mean: mean_new = mean_old + delta / n
        mean += (delta / n)

        # Step 3: Compute delta2 = x - mean_new
        delta2 = x - mean  # Difference between new point and new mean

        # Step 4: Update sum of squared deviations: M2 = M2 + delta * delta2
        M2 += (delta * delta2)

        # Step 5: Calculate variance = M2 / n
        # Note: For sample variance, use M2 / (n-1), but here we use population variance
        if n > 1:
            variance = M2 / n
        else:
            variance = 0  # Variance is undefined for n=1, set to 0

        # Print current iteration results
        print("Add data point: {}".format(x))
        print("Mean = {} Variance = {}".format(mean, variance))

        # Print change from previous iteration (for monitoring convergence)
        print("Delta_mean = {:.6f}, Delta_var = {:.6f}".format(
            abs(mean - previous_mean), abs(variance - previous_variance)))

        # Check convergence: stop if both mean and variance changes are below threshold
        if abs(mean - previous_mean) < threshold and abs(variance - previous_variance) < threshold:
            break

        # Update previous values for next iteration
        previous_mean = mean
        previous_variance = variance

    # Print total number of iterations required for convergence
    print("Total iterations: {}".format(n))


if __name__ == "__main__":
    # Test sequential estimation with N(3.0, 5.0)
    # Expected: mean should converge to ~3.0, variance should converge to ~5.0
    print("=== Testing Sequential Estimation ===")
    sequential_estimation(3.0, 5.0)
