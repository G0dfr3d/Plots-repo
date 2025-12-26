import numpy as np
import matplotlib.pyplot as plt
import os 

os.makedirs("week2", exist_ok=True)

def sigmoid(z):
  return 1 / (1 + np.exp(-z))

def compute_probabilities(weights,data): # this function returns the vector containing the predicted probabilities 
  return sigmoid((data @ weights))


class LogisticRegressor:
  def __init__(self, data, expected_classes ):
    self.data = data
    self.expected_classes = expected_classes
    self.n_samples = self.data.shape[0]
    self.n_features = self.data.shape[1]
    # initialize weights randomly
    self.weights = np.random.rand(self.n_features+1, ) # array of weights/ collumn vector
    self.is_trained = False

  def get_params(self):
    if self.is_trained:
      return self.weights
    else:
      raise ValueError("You need to train the data before you can get the weights. Use the method : .fit()")
  
  def fit(self, max_iterations = 1000, learning_rate = 0.01, reg_const = 0.001):
    
    self.is_trained=True
    # change matrix Z so we can introduce bias in our calculations
    self.data =np.hstack((np.ones((self.n_samples,1)), self.data))

    #hyper-parameters
    max_iterations=1000
    learning_rate =0.01
    reg_const = 0.001 #regularisation constant

    for iteration in range(max_iterations) :

      predicted_probabilities = compute_probabilities(self.weights, self.data)
      error = self.expected_classes - predicted_probabilities
      gradient = reg_const * self.weights - self.data.T @ error
      self.weights -= learning_rate * gradient

      if np.all(gradient<0.001):
        break

  def predict(self, test_data_point):
    test_data_point = np.hstack((np.ones((1,1)), test_data_point))
    if test_data_point.shape[1]!=self.weights.shape[0]:
      raise ValueError('This data point has invalid dimension')
    
    probability= compute_probabilities(self.weights, test_data_point)
    if compute_probabilities(self.weights, test_data_point)>=.5:
      return f"This model predicts class 1 with a probabilit of : {probability}"
    elif compute_probabilities(self.weights, test_data_point)<.5:
      return f"This model predicts class 0 with a probabilit of : {probability}"

  
  def plot(self):
    class1_x_axis, class1_y_axis, class0_x_axis, class0_y_axis, class1_z_axis, class0_z_axis = [], [], [], [], [], []

    for i in range(len(self.expected_classes)):

      if self.expected_classes[i]==0 :
        if self.n_features>=2:
          class0_x_axis.append(self.data[i][1])
          class0_y_axis.append(self.data[i][2])
          if self.n_features==3:
            class0_z_axis.append(self.data[i][3])
      elif self.expected_classes[i]==1:
        if self.n_features>=2:
          class1_x_axis.append(self.data[i][1])
          class1_y_axis.append(self.data[i][2])
          if self.n_features==3:
            class1_z_axis.append(self.data[i][3])

    fig= plt.figure()
    #plot the features
    if self.n_features==2:
      plt.scatter(class0_x_axis, class0_y_axis, color='blue', label ='Class 0')
      plt.scatter(class1_x_axis, class1_y_axis, color='red', label ='Class 1')

      # set up for the boundary plot and for the heat map plot
      column1 = self.data[:,[1]]
      column2 = self.data[:, [2]]

      x_min, x_max = np.min(column1, axis= 0 ), np.max(column1, axis= 0 )
      x = np.linspace(x_min-.1, x_max+.1, 100)

      y_min , y_max = np.min(column2, axis=0), np.max(column2, axis=0)
      y = np.linspace(y_min-.1,y_max+.1,100)

      X,Y = np.meshgrid(x,y)

      grid = np.c_[np.ones((10000,1)), X.ravel(), Y.ravel()]

      # plot boundary line
      F = grid @ self.weights
      F = F.reshape(X.shape)

      plt.contour(X,Y, F, levels=[0.5], colors = "black")

      #plot probability heat map for class 1
      probability_intensity = compute_probabilities(self.weights, grid)
      probability_intensity = probability_intensity.reshape(X.shape)
      heat_map = plt.contourf(X,Y,probability_intensity, levels=1000, cmap = 'inferno', alpha = 0.2)
      fig.colorbar(heat_map, label='P(y=1|x)')

      plt.xlabel("Feature 1")
      plt.ylabel("Feature 2")
      plt.legend()
      plt.title("Logistic Regression with Decision Boundary")
      plt.savefig("week2/logistic-regression-map")
      plt.show()
    
    elif self.n_features==3:

      fig=plt.figure()
      ax=fig.add_subplot(111, projection='3d')
      ax.scatter(class0_x_axis, class0_y_axis,class0_z_axis, color='blue', label ='Class 0')
      ax.scatter(class1_x_axis, class1_y_axis,class1_z_axis, color='red', label ='Class 1')

      # set up for the boundary plot and for the heat map plot
      column1 = self.data[:,[1]]
      column2 = self.data[:, [2]]
      column3 = self.data[:, [3]]

      x_min, x_max = np.min(column1, axis= 0 ), np.max(column1, axis= 0 )
      x = np.linspace(x_min-.1, x_max+.1, 100)

      y_min , y_max = np.min(column2, axis=0), np.max(column2, axis=0)
      y = np.linspace(y_min-.1,y_max+.1,100)

      z_min , z_max = np.min(column3, axis=0), np.max(column3, axis=0)
      z = np.linspace(z_min-.1,z_max+.1,100)

      # plot boundary line
      X,Y = np.meshgrid(x,y)
      grid = np.c_[np.ones((100**2,1)), X.ravel(), Y.ravel()]
      Z = (-self.weights[0] - self.weights[1]*X - self.weights[2]*Y) / self.weights[3]
      ax.plot_surface(X, Y, Z, alpha=0.4, color='green')
      #3d plot labels
      ax.set_xlabel("Feature 1")
      ax.set_ylabel("Feature 2")
      ax.set_zlabel("Feature 3")
      plt.legend()
      plt.title("Logistic Regression with Decision Boundary")
      plt.savefig("week2/logistic-regression-3dmap")
      plt.show()

    else:
      raise ValueError("The data doesn't have the suitable dimensions for plotting")