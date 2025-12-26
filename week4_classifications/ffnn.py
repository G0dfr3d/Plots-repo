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
    A = sigmoid(Z)
    return (1 - A) * A
  elif activation == "relu" :
    return (Z>0).astype(float) #astype(float) ensures we are dealing with numbers instead of bools in case the code doesn't take the bools as 0,1
  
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
class FeedForwardNeuralNetwork:
  def __init__(self, input_data , labels,  n_hidden_neurons, n_classes, weights_std_dev, activation, validation_test = True):
    self.plot_dir = os.path.join("week4_classifications", "plots", "classification_plots", "validation_curve_by_activation")
    os.makedirs(self.plot_dir, exist_ok=True)
    self.validation_test = validation_test
    self.activation = activation
    #modify input data
    self.X = hstackones(input_data)

    #split data, (also note that all the X variables are modified to have a column of ones)
    if len(labels)<20 and validation_test:
      print("Data is too small to split, so during training there will be no validation data nor test data")
      self.validation_test = False
      self.X_train = self.X
      self.labels_train = labels
    elif len(labels)>20 and validation_test:
      self.X_train, self.X_val, self.X_test,  labels_train, self.labels_val, self.labels_test= split_data(self.X, labels)
    elif validation_test==False:
      self.X_train = self.X
      self.labels_train = labels

    #set target matrices
    self.T_train = label_to_target(labels_train,n_samples=len(labels_train), n_classes = n_classes )
    if self.validation_test:
      self.T_val = label_to_target(self.labels_val,n_samples=len(self.labels_val), n_classes = n_classes)
      self.T_test = label_to_target(self.labels_test,n_samples=len(self.labels_test), n_classes = n_classes)

    self.N = self.X_train.shape[0]

    #initialise Weights
    self.W1 = np.random.normal(loc=0, scale=weights_std_dev, size=(self.X.shape[1], n_hidden_neurons))
    self.W2 = np.random.normal(loc=0, scale=weights_std_dev, size=(n_hidden_neurons+1, n_classes))

    #Performance measurements
    self.loss_history = [] #tracks the loss calculated after each iteration
    self.conv_iter = None # iterations to convergence
    self.is_trained = False # Is the model trained?
    self.converged = False

  def get_params(self):
    return self.conv_iter if self.conv_iter is not None else self.max_iter_used
    
  def fit(self, learning_rate = 0.01, max_iter = 1000, reg_const = 0.01): 
    self.max_iter_used = max_iter
    if max_iter < 100: 
      print("max_iter<100 is too low, changing max_iter to 100")
    iter = 0
    consecutive_bad_predictions = 0 

    self.validation_score_history = []
    convergence_threshold = None
    best_validation_score = 0
    opt_W1, opt_W2 = None, None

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
      W2_no_bias = self.W2[1:,:]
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

      #Validation tests
      if self.validation_test==True:
        Z1_val = self.X_val @ self.W1
        A1_val = activation_function(Z1_val, self.activation)
        A1_mod_val = hstackones(A1_val)
        Z2_val = A1_mod_val @ self.W2
        Y_val = softmax(Z2_val)
        
        pred_labels_val = np.argmax(Y_val,axis=1)
        validation_score = np.mean(self.labels_val == pred_labels_val)
        self.validation_score_history.append(validation_score)

      if iter == 10 :
          # loss convergence
          average_initial_loss = np.mean(self.loss_history[:10])
          convergence_threshold = 0.3 * average_initial_loss

      if iter > 10 and convergence_threshold is not None and not self.converged:
          if loss <= convergence_threshold:
              self.conv_iter = iter
              self.converged = True

          #validation scores
          if self.validation_test == True:
            if validation_score > best_validation_score:
              best_validation_score = validation_score
              opt_W1, opt_W2 = self.W1.copy(), self.W2.copy()
              consecutive_bad_predictions = 0 
            elif validation_score < best_validation_score:
              consecutive_bad_predictions+=1
              if consecutive_bad_predictions == 150:
                self.W1, self.W2 = opt_W1, opt_W2
                break #should be breaking from the whole while loop

    # testing on test_data
    if self.validation_test==True:
      Z1_test = self.X_test @ self.W1
      A1_test = activation_function(Z1_test, self.activation)
      A1_mod_test = hstackones(A1_test)
      Z2_test = A1_mod_test @ self.W2
      Y_test = softmax(Z2_test)
      pred_labels_test = np.argmax(Y_test,axis=1)
      test_score = np.mean(self.labels_test == pred_labels_test)

      return best_validation_score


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

  def plot_validation_scores(self):
    rng = np.random.default_rng()
    num = rng.integers(1,100)
    val_his =self.validation_score_history
    val_his = np.array(val_his)
    plt.plot(val_his, label = "Validation Score")
    plt.title("Evolution of accuracy on validation set")
    plt.xlabel("Iterations")
    plt.ylabel("Validation score")
    path = os.path.join(self.plot_dir,f"Validation_curve_{self.activation}_{num}.png")
    plt.savefig(path)
    plt.close()