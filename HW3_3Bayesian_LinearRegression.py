"""
Machine Learning HW3 - Bayesian Linear Regression
This module implements Bayesian Linear Regression with online learning.
Visualizes the learning process at different stages (10, 50, and final data points).
"""

import numpy as np
from HW3_1Random_dataGen import polynomial_basis_linear_model_data_generator
import matplotlib.pyplot as plt


def visualization(ax, a, num_points, x_values, y_values, mean, variance, title):
    """
    Visualizes the regression results including data points, mean prediction,
    and uncertainty bounds (variance).

    Input:
        ax (matplotlib.axes.Axes): Matplotlib axes object to plot on
        a (float): Variance of observation noise
        num_points (int): Number of data points to display (0 means no points, used for ground truth)
        x_values (list): List of x coordinates of observed data points
        y_values (list): List of y coordinates of observed data points
        mean (numpy.ndarray): Posterior mean of weight vector, shape (n, 1)
        variance (numpy.ndarray): Posterior covariance matrix, shape (n, n)
        title (str): Title for the subplot

    Output:
        None (modifies the matplotlib axes object in place)

    Visualization elements:
        - Blue dots: Observed data points
        - Black line: Mean prediction (posterior predictive mean)
        - Red lines: Uncertainty bounds (mean +/- 1 standard deviation)
    """
    # Generate dense x values for smooth plotting
    t = np.linspace(-2, 2, 500)
    mean_predict = np.zeros(500)
    var_predict = np.zeros(500)

    # Compute predictive mean and variance for each x value
    for i in range(500):
        # Construct basis function: X = [t^0, t^1, t^2, ..., t^(n-1)]
        X = np.asarray([t[i]**k for k in range(n)])

        # Predictive mean: X^T * mean
        mean_predict[i] = (X @ mean).item(0)  # item(0) converts 1x1 array to scalar

        # Predictive variance: a + X^T * Sigma * X
        # where a is observation noise variance, Sigma is posterior covariance
        var_predict[i] = (a + X @ variance @ X.T).item(0)

    # Plot observed data points (blue dots)
    ax.plot(x_values[0:num_points], y_values[0:num_points], 'bo', label='Data points')

    # Plot mean prediction (black line)
    ax.plot(t, mean_predict, 'k-', label='Mean prediction')

    # Plot uncertainty bounds (red lines for mean +/- 1 std)
    ax.plot(t, mean_predict + var_predict, 'r-', label='Mean +/- 1 std')
    ax.plot(t, mean_predict - var_predict, 'r-')

    # Optional: fill the area between uncertainty bounds
    # ax.fill_between(t, mean_predict - var_predict, mean_predict + var_predict,
    #                  color='red', alpha=0.3)

    # Set plot limits and title
    ax.set_xlim(-2, 2)
    ax.set_ylim(-20, 20)
    ax.set_title(title)


def bayes_linear_regression(b, n, a, w, threshold=1e-6):
    """
    Performs Bayesian Linear Regression with sequential (online) learning.

    Model:
        y = W^T * phi(x) + e
        where e ~ N(0, a)

    Prior:
        W ~ N(0, b^(-1) * I)
        where b is precision (inverse of variance)

    Posterior update (after observing (x, y)):
        Lambda_new = Lambda_old + (1/a) * phi(x) * phi(x)^T
        Sigma_new = Lambda_new^(-1)
        mean_new = Sigma_new * ((1/a) * phi(x) * y + Lambda_old * mean_old)

    Predictive distribution:
        p(y_new | x_new, data) ~ N(phi(x_new)^T * mean, a + phi(x_new)^T * Sigma * phi(x_new))

    Input:
        b (float): Precision of prior distribution (b = 1/variance_prior)
                  Higher b means stronger prior (less uncertainty)
        n (int): Number of polynomial basis functions (degree = n-1)
        a (float): Variance of observation noise
        w (list): True coefficients for data generation, length n
        threshold (float): Convergence threshold for predictive variance
                          Default is 1e-6

    Output:
        None (prints results and displays visualizations)
        Prints for each iteration:
        - New data point (x, y)
        - Posterior mean vector
        - Posterior covariance matrix
        - Predictive distribution parameters

        Visualizations (2x2 subplot):
        - Top-left: Ground truth (true function without data points)
        - Top-right: Final prediction after convergence
        - Bottom-left: Prediction after 10 data points
        - Bottom-right: Prediction after 50 data points

    Algorithm:
        1. Initialize prior: mean=0, Sigma=(1/b)*I, Lambda=b*I
        2. Generate a new data point (x, y)
        3. Compute posterior: update Lambda, Sigma, mean
        4. Compute predictive distribution
        5. Check convergence: if |delta_var| < threshold, stop
        6. Otherwise, go to step 2
    """
    # Define basis function as lambda: phi(x) = [x^0, x^1, ..., x^(n-1)]
    phi = lambda x: np.array([x**i for i in range(n)]).reshape(1, -1)  # shape: (1, n)

    # Initialize prior distribution: W ~ N(0, b^(-1) * I)
    prior_covariance = np.identity(n) / b  # Covariance matrix: Sigma_0 = (1/b) * I
    prior_lambda_ = np.linalg.inv(prior_covariance)  # Precision matrix: Lambda_0 = b * I
    prior_mean = np.zeros((n, 1))  # Mean vector: mean_0 = 0

    # Storage for observed data points
    x_values, y_values = [], []
    num_points = 0
    previous_predictive_variance = None

    # Create figure with 2x2 subplots
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))

    # Main loop: continue until convergence or max iterations
    while num_points < 1000:
        # Generate a new data point using the polynomial model
        x, y = polynomial_basis_linear_model_data_generator(n, a, w)
        x_values.append(x)
        y_values.append(y)

        print("Add data point ({}, {}):".format(x, y))
        print()

        # Compute basis function for current x: phi(x)
        phi_x = phi(x)  # shape: (1, n), design matrix row

        # ==== Posterior Update ====
        # Update precision matrix: Lambda_new = Lambda_old + (1/a) * phi(x)^T * phi(x)
        posterior_lambda_ = (1 / a) * (phi_x.T @ phi_x) + prior_lambda_

        # Compute posterior covariance: Sigma_new = Lambda_new^(-1)
        posterior_covariance = np.linalg.inv(posterior_lambda_)

        # Update posterior mean: mean_new = Sigma_new * ((1/a) * phi(x)^T * y + Lambda_old * mean_old)
        posterior_mean = posterior_covariance @ ((1 / a) * phi_x.T * y + prior_lambda_ @ prior_mean)

        # Print posterior parameters
        print("Posterior mean:")
        for i in range(n):
            print("    {:.10f}".format(posterior_mean[i, 0]))
        print()
        print("Posterior variance:")
        for i in range(n):
            row_str = "    " + ", ".join(["{:.10f}".format(posterior_covariance[i, j]) for j in range(n)])
            print(row_str)
        print()

        # ==== Predictive Distribution ====
        # For the observed point x, compute predictive distribution
        # Mean: phi(x)^T * posterior_mean
        predictive_mean = (phi_x @ posterior_mean).item(0)

        # Variance: a + phi(x)^T * posterior_covariance * phi(x)
        # This includes both model uncertainty and observation noise
        predictive_variance = a + (phi_x @ posterior_covariance @ phi_x.T).item(0)

        print("Predictive distribution ~ N({:.5f}, {:.5f})".format(
            predictive_mean, predictive_variance))
        print()

        # ==== Convergence Check ====
        if previous_predictive_variance is not None:
            variance_difference = abs(predictive_variance - previous_predictive_variance)

            # Stop if predictive variance change is below threshold
            if variance_difference < threshold:
                break

        previous_predictive_variance = predictive_variance

        # Update prior for next iteration (online learning)
        prior_lambda_ = posterior_lambda_
        prior_covariance = posterior_covariance
        prior_mean = posterior_mean

        # ==== Save Snapshots for Visualization ====
        # After 10 data points
        if num_points == 9:
            visualization(axs[1, 0], a, num_points + 1, x_values, y_values,
                         posterior_mean, posterior_covariance,
                         'After {} incomes'.format(num_points + 1))

        # After 50 data points
        if num_points == 49:
            visualization(axs[1, 1], a, num_points + 1, x_values, y_values,
                         posterior_mean, posterior_covariance,
                         'After {} incomes'.format(num_points + 1))

        num_points += 1

    # ==== Final Visualizations ====
    # Top-right: Final prediction result
    visualization(axs[0, 1], a, num_points, x_values, y_values,
                 posterior_mean, posterior_covariance, 'Predict result')

    # Top-left: Ground truth (no data points, just the true function)
    # Use w as mean and zero covariance (no uncertainty for ground truth)
    w_array = np.array(w).reshape(n, 1)  # Convert w to numpy array
    visualization(axs[0, 0], a, 0, x_values, y_values,
                 w_array, np.zeros((n, n)), 'Ground truth')

    # Adjust spacing between subplots
    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    plt.show()

    print("Total number of iterations: {}".format(num_points))


if __name__ == "__main__":
    # ==== Test Case 1 ====
    print("=== Case 1: b=1, n=4, a=1, w=[1,2,3,4] ===")
    b = 1    # Prior precision (weak prior)
    n = 4    # Polynomial degree = 3 (cubic)
    a = 1    # Observation noise variance
    w = [1, 2, 3, 4]  # True coefficients: y = 1 + 2x + 3x^2 + 4x^3 + noise
    bayes_linear_regression(b, n, a, w)

    # ==== Test Case 2 (uncomment to run) ====
    # print("\n=== Case 2: b=100, n=4, a=1, w=[1,2,3,4] ===")
    # b = 100  # Strong prior
    # n = 4
    # a = 1
    # w = [1, 2, 3, 4]
    # bayes_linear_regression(b, n, a, w)

    # ==== Test Case 3 (uncomment to run) ====
    # print("\n=== Case 3: b=1, n=3, a=3, w=[1,2,3] ===")
    # b = 1
    # n = 3    # Polynomial degree = 2 (quadratic)
    # a = 3    # Higher noise
    # w = [1, 2, 3]
    # bayes_linear_regression(b, n, a, w)
