"""
Machine Learning HW3 - Random Data Generator
This module implements two data generators:
1. Univariate Gaussian data generator using Box-Muller transform
2. Polynomial basis linear model data generator
"""

import numpy as np


def univariate_gaussian_data_generator(m, s):
    """
    Generates a single data point from a univariate Gaussian distribution N(m, s).
    Uses the Box-Muller transform to convert uniform random variables to Gaussian.

    Algorithm:
    - Generate two independent uniform random variables u1, u2 from U(0, 1)
    - Transform to standard normal using:
      z0 = sqrt(-2 * ln(u1)) * cos(2 * pi * u2)
      z1 = sqrt(-2 * ln(u1)) * sin(2 * pi * u2)
    - Scale and shift to target distribution: x = m + sqrt(s) * z1

    Input:
        m (float): Expectation value or mean of the distribution
        s (float): Variance of the distribution (not standard deviation)

    Output:
        float: A single data point sampled from N(m, s)

    Example:
        >>> data_point = univariate_gaussian_data_generator(3.0, 5.0)
        >>> # Returns a value from N(3.0, 5.0)
    """
    # Generate two independent uniform random variables from U(0, 1)
    u1 = np.random.uniform(0, 1)
    u2 = np.random.uniform(0, 1)

    # Box-Muller transform: Convert uniform to standard normal N(0, 1)
    # z0 = sqrt(-2 * ln(u1)) * cos(2 * pi * u2)
    z0 = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)

    # z1 = sqrt(-2 * ln(u1)) * sin(2 * pi * u2)
    z1 = np.sqrt(-2.0 * np.log(u1)) * np.sin(2.0 * np.pi * u2)

    # Transform from N(0, 1) to N(m, s)
    # Formula: x = m + sqrt(variance) * z
    return m + z1 * np.sqrt(s)


def polynomial_basis_linear_model_data_generator(n, a, w):
    """
    Generates a data point (x, y) from a polynomial basis linear model.

    Model: y = W^T * phi(x) + e
    where:
        - phi(x) = [1, x, x^2, ..., x^(n-1)] is the polynomial basis function
        - W is the coefficient vector
        - e ~ N(0, a) is Gaussian noise with variance a

    Input:
        n (int): Basis number, determines the polynomial degree (n-1)
        a (float): Variance of the Gaussian noise term e
        w (list or array): Coefficient vector of length n, e.g., [w0, w1, w2, ...]
                          For n=2: y = w0*x^0 + w1*x^1 + e = w0 + w1*x + e

    Output:
        tuple: (x, y) where
            - x (float): Input value uniformly sampled from [-1.0, 1.0]
            - y (float): Output value computed as y = sum(w_i * x^i) + noise

    Constraints:
        - x is uniformly distributed in the range [-1.0, 1.0]

    Example:
        >>> x, y = polynomial_basis_linear_model_data_generator(4, 1.0, [1, 2, 3, 4])
        >>> # For n=4: y = 1*x^0 + 2*x^1 + 3*x^2 + 4*x^3 + e
        >>> # where e ~ N(0, 1.0)
    """
    # Generate x uniformly from [-1.0, 1.0]
    x = np.random.uniform(-1, 1)

    # Construct polynomial basis function: phi(x) = [x^0, x^1, x^2, ..., x^(n-1)]
    phi = np.array([x**i for i in range(n)])

    # Compute ideal y without noise: y_ideal = W^T * phi(x)
    y_ideal = np.dot(w, phi)

    # Generate Gaussian noise with mean=0 and variance=a
    e = univariate_gaussian_data_generator(0, a)

    # Compute final y with noise: y = W^T * phi(x) + e
    y = np.dot(w, phi) + e
    y_ = float(y)

    return x, y_


if __name__ == "__main__":
    # Test univariate Gaussian data generator
    print("=== Testing Univariate Gaussian Data Generator ===")
    m = 0
    s = 1
    print("Univariate Gaussian Data Point (mean=0, var=1):", univariate_gaussian_data_generator(m, s))
    print()

    # Test polynomial basis linear model data generator
    print("=== Testing Polynomial Basis Linear Model Data Generator ===")
    n = 4
    a = 1
    w = [1, 2, 3, 4]
    print("Polynomial Basis Linear Model Data Point (n=4, a=1, w=[1,2,3,4]):")
    print(polynomial_basis_linear_model_data_generator(n, a, w))
