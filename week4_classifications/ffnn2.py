import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

def sigmoid(Z):
  return 1 / (1 + np.exp(-Z))

def activation_function(Z, activation):
  if activation == "sigmoid" :
    return sigmoid(Z)
  if activation == "relu" :
    return np.maximum(0, Z)

def dA_dZ(Z, activation):
  if activation == "sigmoid" :
    return (1 - sigmoid(Z)) * sigmoid(Z)
  elif activation == "relu" :
    return (Z>0).astype(float) #ensures the bools are converted to 0. and 1. 
  
def softmax(Z):
  max_Z = np.max(Z,axis=1, keepdims=True)
  max_Z = np.reshape(max_Z, shape=(-1,1))
  Z_norm = Z-max_Z  # to avoid overflow
  Z_exp = np.exp(Z_norm)
  Z_out = Z_exp / np.sum(Z_exp, axis=1, keepdims=True)
  return Z_out

def hstackones(A):
  return np.hstack((np.ones((A.shape[0],1)),A))

# This allows us regularise the weights without adding biases(which is what we want)
def zero_top_row(W):
   W_copy = W.copy() # to avoid changing W forever
   W_copy[0,:]=0
   return W_copy

#check this logic
#converting labels (expected user input) into one-hot encoded matrix (target matrix for matrix computations)
def label_to_target(labels, n_samples, n_classes):
  target = np.zeros((n_samples, n_classes))
  target[np.arange(len(labels)),labels]=1
  return target

 # Splits the data into training set, validation set and test set, this will only happen when the number of samples>=20
def split_data(X, labels):
  if len(X) != len(labels):
    print("The input data and labels have incompatible dimensions")
  n= len(labels)
  if 20<=n<=500:
    temp_ratio = 0.2
    test_ratio = 0.5
  elif 500<n<=5000:
    temp_ratio = 0.1
    test_ratio = 0.5
  elif n>5000:
    temp_ratio = 0.07
    test_ratio = 5/7
  
  X_train,X_temp, labels_train, labels_temp = train_test_split(X,labels, test_size=temp_ratio, random_state=42, shuffle=True)
  X_val, X_test, labels_val, labels_test = train_test_split(X_temp, labels_temp, test_size=test_ratio, random_state=42, shuffle=True)

  return X_train, X_val, X_test, labels_train , labels_val , labels_test

# lab
class FeedForwardNeuralNetwork2:
  def __init__(self, input_data , labels,  n_hidden_neurons, n_classes, weights_std_dev, activation):
    self.plot_dir = os.path.join("week4_classifications", "plots", "classification_plots")
    os.makedirs(self.plot_dir, exist_ok=True)

    self.activation = activation
    #modify input data
    self.X = hstackones(input_data)

    #split data, (also note that all the X variables are modified to have a column of ones)
    self.is_data_split=True
    if len(labels)<20:
      print("Data is too small to split, so during training there will be no validation data nor test data")
      self.is_data_split = False
    else:
      self.X_train, self.X_val, self.X_test,  labels_train, self.labels_val, self.labels_test= split_data(self.X, labels)

    #set target matrices
    self.T_train = label_to_target(labels_train,n_samples=len(labels_train), n_classes = n_classes )
    self.T_val = label_to_target(self.labels_val,n_samples=len(self.labels_val), n_classes = n_classes)
    self.T_test = label_to_target(self.labels_test,n_samples=len(self.labels_test), n_classes = n_classes)

    #initialise Weights
    self.W1 = np.random.normal(loc=0, scale=weights_std_dev, size=(self.X.shape[1], n_hidden_neurons))
    self.W2 = np.random.normal(loc=0, scale=weights_std_dev, size=(n_hidden_neurons+1, n_classes))

    #Performance measurements
    self.loss_history = [] #tracks the loss calculated after each iteration
    
    self.is_trained = False # Is the model trained?
    self.N = self.X_train.shape[0]


  def get_params(self):
    return self.converged_at, self.avg_initial_loss, np.array(self.loss_history)
    
  def fit(self, learning_rate = 0.01, max_iter = 1000, reg_const = 0.01): 
    if max_iter < 100: 
      print("max_iter<100 is too low, changing max_iter to 100")
    iter = 0
    convergence_streak = 0 # counts how many times we haven't exceeded the threshold of convergence
    converged = False
    consecutive_bad_predictions = 0 
    while iter<max_iter:
    #Neuron excitations
      Z1 = self.X_train @ self.W1
      A1 = activation_function(Z1, self.activation)
      A1_mod = hstackones(A1)
      Z2 = A1_mod @ self.W2
      Y = softmax(Z2)
      #W2
      dL_Z2 = (Y-self.T_train)
      dL_dW2 = (A1_mod.T @ dL_Z2)/self.N
      #W1}
      W2_no_bias = self.W2[1:,:] #removes the bia terms from W2
      dL_dA1 = dL_Z2 @ W2_no_bias.T
      dL_dZ1 = dL_dA1 * dA_dZ(Z1,self.activation)
      dL_dW1 = (self.X_train.T @ dL_dZ1)/self.N
      #Update weights
      self.W1 -= learning_rate * (dL_dW1 + reg_const*zero_top_row(self.W1))
      self.W2 -= learning_rate * (dL_dW2 + reg_const*zero_top_row(self.W2))

      iter += 1

      #Loss 
      loss = -np.sum(self.T_train*np.log(Y + 1e-15))/self.N
      self.loss_history.append(loss)
      if iter == 10:
        self.avg_initial_loss = np.mean(np.array(self.loss_history))
      
  def predict(self,X,labels):
    X = hstackones(X)
    Z1 = X @ self.W1
    A1 = activation_function(Z1, self.activation)
    A1_mod = hstackones(A1)
    Z2 = A1_mod @ self.W2
    Y = softmax(Z2)
    predicted_labels = np.argmax(Y,axis=1)
    accuracy_score = np.mean(labels == predicted_labels)

    return accuracy_score

  def plot_loss(self):
    loss_array = np.array(self.loss_history)
    if self.activation == 'relu':
      plt.plot(loss_array, label = 'Loss against iterations (ReLu)')
      plt.xlabel('Iteration')
      plt.ylabel('Loss')
      plt.title('ReLU : Loss vs iterations')
      plt.savefig(os.path.join(self.plot_dir, 'loss_against_iterations_ReLU.png'))
      plt.show()
    elif self.activation == 'sigmoid':
      plt.plot(loss_array, label = 'Loss against iterations (Sigmoid)')
      plt.xlabel('Iteration')
      plt.ylabel('Loss')
      plt.title('Sigmoid : Loss vs iterations')
      plt.savefig(os.path.join(self.plot_dir, 'loss_against_iterations_Sigmoid.png'))
      plt.show()

