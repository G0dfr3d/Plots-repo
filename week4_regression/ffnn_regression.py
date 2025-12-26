import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

def sigmoid(Z):
    # Clip extreme values then use a tanh-based expression of sigmoid
    Zc = np.clip(Z, -60, 60)          # keeps Z in a safe numeric range
    return 0.5 * (1.0 + np.tanh(0.5 * Zc)) # sigmoid function in terms of tanh

def activation_function(Z, activation):
  if activation == "sigmoid" :
    return sigmoid(Z)
  if activation == "relu" :
    return np.maximum(0, Z)
  
def dA_dZ(Z, activation):
    if activation == "sigmoid":
        A = sigmoid(Z)                # compute once, reuse
        return A * (1.0 - A)          # derivative of sigmoid
    elif activation == "relu":
        return (Z > 0).astype(float)

def RMSE(t,y):
  e = t - y
  n = len(t)
  return np.sqrt((e.T @ e) / n )/np.std(t)
  
def hstackones(A):
  return np.hstack((np.ones((A.shape[0],1)),A))


# This allows us regularise the weights without adding biases(which is what we want)
def zero_top_row(W):
   W_copy = W.copy() # to avoid changing W forever
   W_copy[0,:]=0
   return W_copy

def clip_inplace(A, lim=5.0):  # to limit the sizes of the gradient values
    np.clip(A, -lim, lim, out=A)

 # Splits the data into training set, validation set and test set, this will only happen when the number of samples>=20
def split_data(X, y_true):
  if len(X) != len(y_true):
    print("The input data and output have incompatible dimensions")
  n= len(y_true)
  if 20<=n<=500:
    temp_ratio = 0.2
    test_ratio = 0.5
  elif 500<n<=5000:
    temp_ratio = 0.1
    test_ratio = 0.5
  elif n>5000:
    temp_ratio = 0.07
    test_ratio = 5/7
  
  X_train,X_temp, y_true_train, y_true_temp = train_test_split(X,y_true, test_size=temp_ratio, random_state=42, shuffle=True)
  X_val, X_test, y_true_val, y_true_test = train_test_split(X_temp, y_true_temp, test_size=test_ratio, random_state=42, shuffle=True)

  return X_train, X_val, X_test, y_true_train , y_true_val , y_true_test

# lab
class FeedForwardNeuralNetworkRegression:
  def __init__(self, input_data , output,  n_hidden_neurons, weights_std_dev, activation):
    self.plot_dir = os.path.join("week4_classifications", "plots", "classification_plots", "validation_curve_by_activation")
    os.makedirs(self.plot_dir, exist_ok=True)

    self.activation = activation
    #modify input data
    self.X = hstackones(input_data)
    self.y_true = output

    #split data, (also note that all the X variables are modified to have a column of ones)
    self.is_data_split=True
    if len(input_data)<20:
      print("Data is too small to split, so during training there will be no validation data nor test data")
      self.is_data_split = False
    else:
      self.X_train, self.X_val, self.X_test,  self.t_train, self.t_val, self.t_test= split_data(self.X, output)

    #initialise Weights
    fan_in1 = self.X.shape[1]  # input dim including bias column
    if self.activation == "relu":
        std1 = np.sqrt(2.0 / fan_in1)     # He for ReLU
    else:
        std1 = np.sqrt(1.0 / fan_in1)     # Xavier for sigmoid

    self.W1 = np.random.normal(0.0, std1, size=(fan_in1, n_hidden_neurons))

    fan_in2 = n_hidden_neurons + 1        # +1 for bias in hidden->out
    if self.activation == "relu":
        std2 = np.sqrt(2.0 / fan_in2)
    else:
        std2 = np.sqrt(1.0 / fan_in2)

    self.W2 = np.random.normal(0.0, std2, size=(fan_in2, 1))

    #Performance measurements
    self.RMSE_history = [] #tracks the RMSE calculated after each iteration
    
    self.is_trained = False # Is the model trained?

    self.N = self.X_train.shape[0]



  def get_params(self):
    return self.converged_at, self.avg_initial_RMSE, np.array(self.RMSE_history)
    
  def fit(self, learning_rate = 0.01, max_iter = 1000, reg_const = 0.01): 
    if max_iter < 100: 
      print("max_iter<100 is too low, changing max_iter to 100")
    iter = 0
    consecutive_bad_predictions = 0 
    self.validation_RMSE_history = []

    while iter<max_iter:
    #Neuron excitations
      Z1 = self.X_train @ self.W1
      A1 = activation_function(Z1, self.activation)
      A1_mod = hstackones(A1)
      y = A1_mod @ self.W2
      e = y - self.t_train 

      #W2
      dG_dW2 = 2/self.N * (A1_mod.T @ e )
      #W1}
      W2_no_bias = self.W2[1:,:]
      dG_dA1 = 2/self.N * e @ W2_no_bias.T
      dG_dZ1 = dG_dA1 * dA_dZ(Z1,self.activation)
      dG_dW1 = (self.X_train.T @ dG_dZ1)/self.N

      #Update weights
      clip_inplace(dG_dW1, 10.0)
      clip_inplace(dG_dW2, 10.0)
      self.W1 -= learning_rate * (dG_dW1 + reg_const*zero_top_row(self.W1))
      self.W2 -= learning_rate * (dG_dW2 + reg_const*zero_top_row(self.W2))

      iter += 1

      #RMSE 
      rmse = np.sqrt(1/self.N * (e.T @ e) )/np.std(self.t_train)
      self.RMSE_history.append(rmse)

      #Validation tests
      if self.is_data_split==True:
        Z1_val = self.X_val @ self.W1
        A1_val = activation_function(Z1_val, self.activation)
        A1_mod_val = hstackones(A1_val)
        y_val = A1_mod_val @ self.W2
        
         #!!! get t_valk
        validation_RMSE = RMSE(self.t_val, y_val)
        self.validation_RMSE_history.append(validation_RMSE)

        if iter == 10 :
          best_validation_RMSE = validation_RMSE
          opt_W1, opt_W2 = self.W1.copy(), self.W2.copy()
        elif iter > 10:
          if validation_RMSE < best_validation_RMSE:
            best_validation_RMSE = validation_RMSE
            opt_W1, opt_W2 = self.W1.copy(), self.W2.copy()
            consecutive_bad_predictions = 0 
          elif validation_RMSE > best_validation_RMSE:
            consecutive_bad_predictions+=1
            if consecutive_bad_predictions == 30:
              self.W1, self.W2 = opt_W1, opt_W2
              break #should be breaking from the whole while loop
    # testing on test_data
    
    if self.is_data_split==True:
      Z1_test = self.X_test @ self.W1
      A1_test = activation_function(Z1_test, self.activation)
      A1_mod_test = hstackones(A1_test)
      y_test = A1_mod_test @ self.W2
      pred_test = y_test
      test_RMSE = RMSE(self.t_test, y_test)

  def predict(self,X,y_true):
    '''Returns root mean squared error in the prediction'''
    X = hstackones(X)
    Z1 = X @ self.W1
    A1 = activation_function(Z1, self.activation)
    A1_mod = hstackones(A1)
    y = A1_mod @ self.W2
    RMSE_error = RMSE(y_true,y)

    return RMSE_error

  def plot_RMSE(self):
    '''Plots normalised root mean squared error over the iterations normalised by the standard deviation of the true values'''
    RMSE_array = np.array(self.RMSE_history)
    if self.activation == 'relu':
      plt.plot(RMSE_array, label = 'Mean Squared Error against iterations (ReLu)')
      plt.xlabel('Iteration')
      plt.ylabel('Mean Squared Error')
      plt.title('ReLU : Mean Squared Error vs iterations')
      plt.savefig(os.path.join(self.plot_dir, 'RMSE_against_iterations_ReLU.png'))
      plt.show()
      plt.close()
    elif self.activation == 'sigmoid':
      plt.plot(np.sqrt(RMSE_array), label = 'Mean Squared Error against iterations (Sigmoid)')
      plt.xlabel('Iteration')
      plt.ylabel('Mean Squared Error')
      plt.title('Sigmoid : Mean Squared Error vs iterations')
      plt.savefig(os.path.join(self.plot_dir, 'RMSE_against_iterations_Sigmoid.png'))
      plt.show()
      plt.close()

  def plot_validation_RMSE(self):
    '''RMSE normalised by stdev of true values'''
    rng = np.random.default_rng()
    num = rng.integers(1,100)
    val_his = self.validation_RMSE_history
    plt.plot(val_his, label = "Validation Root Mean Squared Error")
    plt.title("Evolution of Root Mean Squared error on validation set")
    plt.xlabel("Iterations")
    plt.ylabel("Validation score")
    path = os.path.join(self.plot_dir,f"Validation_curve_{self.activation}_{num}.png")
    plt.savefig(path)
    plt.close()

  def plot_surface(self):
    fig = plt.figure()
    ax = fig.add_subplot(111,projection = "3d")
    ax.scatter(self.X[:,1], self.X[:,2],self.y_true)
    '''Plotting the surface of the validation RMSE'''
    x1_min , x1_max = self.X[:,1].min(), self.X[:,1].max()
    x2_min , x2_max = self.X[:,2].min(), self.X[:,2].max()
    x1 = np.linspace(x1_min-.1,x1_max+.1,100)
    x2 = np.linspace(x2_min-.1,x2_max+.1,100)
    X1,X2 = np.meshgrid(x1,x2)
    

    