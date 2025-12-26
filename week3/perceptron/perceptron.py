# In this code, 
import numpy as np
import matplotlib.pyplot as plt
import os as os

class Perceptron:
  def __init__(self, X, target ):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    self.plot_dir = os.path.join(script_dir,"perceptron_plots")
    os.makedirs(self.plot_dir, exist_ok=True)
    self.X = X
    self.target = target # 
    
    if not np.all((self.target == 1) | (self.target == -1)):
      raise ValueError("The target values should have entries of either 1 or -1") 

    # propertes and modification of X/data
    self.num_of_features = self.X.shape[1]
    self.num_of_data_points = self.X.shape[0]
    self.X_mod = np.hstack((np.ones((self.num_of_data_points,1)),self.X))

    #weights
    self.weights = np.random.rand(self.num_of_features+1,)
    self.weights_evolution = [] # to track the weights at each iteration
    self.weights_evolution.append(self.weights)

    # to store the number of misclassified points at each iteration fir plotting, 
  
    self.error = [] 
    self.error.append(sum(self.X_mod @ self.weights * self.target <= 0)) # initial error after randomisation of weights

  def get_params(self):
    return {
      'weights': self.weights,
      'error': self.error
    }
  
  def fit(self, learning_rate = 0.01, max_iter =1000, weight_tolerance = 0.01):
    iter = 0
    while iter < max_iter:
      products = self.X_mod @ self.weights * self.target
      misclassified_X_mod_indices = [ index for index,product in enumerate(products) if product <= 0]
      if len(misclassified_X_mod_indices) == 0:
        break
      for i in misclassified_X_mod_indices:
        self.weights += learning_rate * self.X_mod[i] * self.target[i]
        self.weights_evolution.append(self.weights.copy())
      self.error.append( sum(self.X_mod @ self.weights * self.target <= 0))
      iter += 1
      if all(abs(self.weights_evolution[-1]-self.weights_evolution[-2]) < weight_tolerance) and iter<max_iter*0.2:
        break
    self.weights_evolution = np.array(self.weights_evolution)
    return f" weights:{self.weights}, iterations:{iter},X_mod={self.X_mod}"
  
  def predict(self, X):
    X_mod = np.hstack((np.ones((X.shape[0],1)),X))
    labels = np.sign(X_mod @ self.weights) #returns only 1s and -1s
    return labels
  
  def calc_accuracy(self,true_labels,pred_labels):
    accuracy =np.mean(true_labels==pred_labels)
    return accuracy


  
  def plot_error(self):
    self.error = np.array(self.error)
    plt.plot(self.error)
    plt.title('Error over iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Error')
    plt.show()

  def plot_decision_boundary(self):
    if self.num_of_features == 2:
      try:
        #scatter plot of the data points
        clas_0_points = self.X[self.target == -1,:]
        class_1_points = self.X[self.target == 1, :]
        plt.scatter(clas_0_points[:,0],clas_0_points[:,1], color='blue', label='Data Points from class 0')
        plt.scatter(class_1_points[:,0], class_1_points[:,0], color='red', label='Data Points from class 1')

        # plotting the decision boundary
        x1_min,x1_max = self.X_mod[:,1].min(), self.X_mod[:,1].max()
        x1 = np.linspace(x1_min, x1_max, 100)
        x2 = -(self.weights[0] + self.weights[1] * x1) / self.weights[2]  # decision boundary equation
        plt.plot(x1, x2, color='green', label='Decision Boundary')
        file_name = "2D_decision_boundary_plot.png"
        plot_path = os.path.join(self.plot_dir,file_name)
        plt.savefig(plot_path)
        plt.show()
      except Exception as e:
        print(f"An error occurred while plotting the decision boundary: {e}")
    elif self.num_of_features == 3:
      try:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        #scatter plot of the data points
        clas_0_points = self.X[self.target == -1]
        class_1_points = self.X[self.target == 1]
        ax.scatter(clas_0_points[:,0], clas_0_points[:,1], clas_0_points[:,2], color='blue', label='Data Points from class 0')
        ax.scatter(class_1_points[:,0], class_1_points[:,1], class_1_points[:,2], color='red', label='Data Points from class 1')

        # plotting the decision boundary
        x1_min, x1_max = self.X_mod[:,1].min(), self.X_mod[:,1].max()
        x2_min, x2_max = self.X_mod[:,2].min(), self.X_mod[:,2].max()
        x1 = np.linspace(x1_min, x1_max, 100)
        x2 = np.linspace(x2_min, x2_max, 100)
        X1, X2 = np.meshgrid(x1, x2)
        X3 = -(self.weights[0] + self.weights[1] * X1 + self.weights[2] * X2) / self.weights[3] 
        X3 = X3.reshape(X1.shape)
        ax.plot_surface(X1,X2,X3, color='green', alpha=0.5)
        plt.title('Decision Boundary in 3D and data points')
        file_name = "3D_decision_boundary_plot.png"
        plot_path = os.path.join(self.plot_dir,file_name)
        plt.savefig(plot_path)
        plt.show()
      except Exception as e:
        print(f"An error occurred while plotting the decision boundary: {e}")
    else : 
      print("Decision boundary plotting is only for data containing 2 or 3 features")
    

  def plot_weight_evolution(self):
    if self.num_of_features == 2:
      self.weights_evolution = np.array(self.weights_evolution)
      fig = plt.figure()
      ax = fig.add_subplot(111, projection='3d')
      ax.plot(self.weights_evolution[:,0], self.weights_evolution[:,1], self.weights_evolution[:,2], marker='o')
      plt.title('Weight Evolution over iterations')
      ax.set_xlabel('Bias')
      ax.set_ylabel('Weight 1')
      ax.set_zlabel('Weight 2')
      file_name = "weight_evolution_plot.png"    
      plot_path = os.path.join(self.plot_dir,file_name)
      plt.savefig(plot_path)
      plt.show()
    else :
      print("Weight evolution plotting is only for data containing 2 features")