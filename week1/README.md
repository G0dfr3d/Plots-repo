from pathlib import Path

readme_content = """\

# Week 1 – Generalised Linear Regression

### What this is

This is a generalised linear regression model I made from scratch using only NumPy and Matplotlib. It uses gradient descent and works for **any number of features**, not just one. I replaced my older week 1 project with this because it’s more powerful and more like what you’d do in proper ML code.

---

### What it does

- Learns weights using gradient descent
- Adds a bias (intercept) term automatically
- Works for 1D, 2D, and multi-feature data
- Plots:
  - Loss function (cost vs. iterations)
  - Regression line or surface if possible (for 1 or 2 features)
  - Loss surface (if only 1 feature)

---

### Files I made

#### `data_utils_2.py`

Generates the dataset:

- Random features `X`
- Random weights `W`
- Labels `Y` computed as `X@W + noise`
- Returns all 3: `X, Y, W_real`

#### `linear_regressor_2.py`

Main model class `LinearRegressor2`. Has:

- `__init__()` – sets up everything
- `fit()` – trains using gradient descent
- `get_params()` – lets you access final weights etc.
- `plot_regression()` – plots 2D or 3D data + regression line/surface
- `plot_loss()` – shows how loss drops during training
- `plot_loss_surface()` – plots the loss function in 3D (only for 1 feature)

#### `test_2.py`

This is the script that runs everything:

- Loads generated data
- Trains the model
- Prints learned weights and true weights
- Plots everything

---

### Stuff I learned

- How to do matrix-based gradient descent properly
- Why to use bias terms
- How to plot 3D graphs in Matplotlib
- Importance of using flat arrays vs. column vectors
- How to make code more modular and readable

---

### Example usage

```python
X, Y_hat, W_real = generate_data(matrix_height=100, matrix_width=3)
model = LinearRegressor2(X, Y_hat)
model.fit()
model.plot_regression()
model.plot_loss()
```
