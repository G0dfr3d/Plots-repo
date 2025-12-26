from data_utils import generate_data
from linear_regressor import LinearRegressor2
import numpy as np

data = generate_data(matrix_height=100,matrix_width=3) # 5x5 matrix , weights not stated
X,Y_hat,W_real = data

#print(f"shape of X: {X.shape}, shape of Y_hat: {Y_hat.shape}")

LinearRegressor = LinearRegressor2(X,Y_hat)
fit = LinearRegressor.fit()

error_in_W = np.mean((W_real-LinearRegressor.get_params()[0])**2)

print(f"{fit}, real W ={W_real}, therefore the error in W is {error_in_W*100} %")



LinearRegressor.plot_loss_curve()

if X.shape[1]==1 :
  LinearRegressor.plot_regression()
  LinearRegressor.plot_loss_surface()
elif X.shape[1]==2 :
  LinearRegressor.plot_regression()

