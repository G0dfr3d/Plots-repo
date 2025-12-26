import numpy as np

def generate_complex_data(n_samples):
    """
    Generates a synthetic regression dataset with 10 input features.

    Steps:
    1. Creates X: N samples × 10 features, each feature sampled uniformly from [-3, 3].
    2. Computes y: a nonlinear function of the 10 features, involving
       - sin, cos, tanh, exp, log, sqrt
       - products and sums of features
       - cross-feature interactions
    3. Returns (X, y) where:
       - X shape: (N, 10)
       - y shape: (N, 1)
    
    This is useful for testing regression models on complex, nonlinear, multi-feature data.
    """
    # Step 1: Create random features
    X = np.random.uniform(-3, 3, size=(n_samples, 10))
    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9 = [X[:, i] for i in range(10)]

    # Step 2: Compute nonlinear target
    y = (
        np.sin(x0)
        + 0.5 * np.cos(2*x1 + x2)
        + 0.3 * x0 * x2
        + np.log(np.abs(x1*x2) + 1)
        + np.tanh(x3 * x4 - x5)
        + np.sqrt(np.abs(x6) + 1)
        + np.sin(x7 * x8) / (np.abs(x9) + 1)
        + 0.1 * (x0**2 + x3**2 - x9)
    )

    # Step 3: Return shapes ready for ML models
    return X, y.reshape(-1, 1)