import numpy as np
import matplotlib.pyplot as plt
import os
class Softmax: 
  def __init__(self, X, T, regularisation_const=.001,weights_std_dev = 0.1):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    self.plot_dir = os.path.join(script_dir,"softmax_plots")
    os.makedirs(self.plot_dir, exist_ok=True)

    self.X = X
    self.T = T # target, number of classes T.shape[1]
    self.regularisation_const = regularisation_const

    #properties of X/data
    self.M = X.shape[1] #nummber of features
    self.N = X.shape[0] #number of data points
    self.X_mod = np.hstack((np.ones((self.N,1)),self.X))
    #
    self.C = self.T.shape[1] #number of classes
    self.Y = np.full((self.N,self.C),np.nan)

    #weights
    self.weights = np.random.normal(0,weights_std_dev,(self.M + 1, self.C))
    
    # allows error to be plotted
    self.loss_list = [] # list to store the MSE at each iteration
    self.is_data_trained = False

  def get_params(self):
    return {"weights": self.weights, "error_evolution": self.loss_list}
  
  def fit(self, learning_rate=0.01, max_iter=500):
    iter = 0
    for i in range(max_iter):
      logits = self.X_mod @ self.weights
      max_logits = logits.max(axis=1,keepdims=True)  # for numerical stability
      exp_logits = np.exp(logits-max_logits)
      logits1 = exp_logits/ np.sum(exp_logits, axis=1, keepdims=True)  # shape: (N, K), 
      self.Y = logits1

      #regularisation
      mask = np.ones((self.M+1,self.C))
      mask[0,:] = 0
      reg_term = .5* self.regularisation_const*mask*self.weights

      Error = self.Y - self.T
      dG = self.X_mod.T @ Error 
      self.weights-= (learning_rate * dG + reg_term)
      
      #adding error to the list
      loss = -np.sum(self.T*np.log(self.Y + 1e-10))/self.N
      self.loss_list.append(loss)
      iter+=1

    self.is_data_trained = True
  
  #predicts what class the object 
  def predict(self,X):
    if self.is_data_trained==False:
      print("Model has not been trained")
      return None
    X_mod = np.hstack((np.ones((X.shape[0],1)),X))
    logits = X_mod @ self.weights
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits-max_logits)
    logits1 = exp_logits/ np.sum(exp_logits, axis=1, keepdims=True)
    pred_labels = np.argmax(logits1,axis=1)
    return pred_labels
  
  def calc_accuracy(self, true_labels, pred_labels):
    accuracy = np.mean(true_labels==pred_labels)
    return accuracy


  def plot_loss(self):
    if not self.is_data_trained:
      print("Data is not trained yet. Please train the model first.")
      return
    loss_array = np.array(self.loss_list)
    plt.plot(np.arange(0,len(loss_array),1),loss_array)
    plt.title('loss over iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.show()

  
  def plot_decision_boundaries(self, resolution=200):
    if self.M ==2 :
      x_min, x_max = self.X[:, 0].min() - 1, self.X[:, 0].max() + 1
      y_min, y_max = self.X[:, 1].min() - 1, self.X[:, 1].max() + 1
      xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                          np.linspace(y_min, y_max, resolution))
      
      grid = np.c_[xx.ravel(), yy.ravel()]
      grid_mod = np.hstack((np.ones((grid.shape[0], 1)), grid))  # Add bias

      logits = grid_mod @ self.weights  # shape: (N_grid, K)
      max_logits = np.max(logits,axis=1,keepdims=True)
      exp_logits = np.exp(logits-max_logits)
      softmax = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
      prob_class1 = softmax[:,1]

      plt.figure(figsize=(8,6))
      plt.contourf(xx, yy, prob_class1.reshape(xx.shape), alpha=0.3, levels=100, cmap="inferno")
      cbar=plt.colorbar()
      cbar.set_label('Probability of class 1')

      # plot data points
      for i in range(self.C):
          class_points = self.X[self.T[:, i] == 1]
          plt.scatter(class_points[:, 0], class_points[:, 1], label=f"Class {i}")
      
      plt.title("True Decision Boundaries (argmax of Softmax), ")
      plt.xlabel("x1")
      plt.ylabel("x2")
      plt.legend()
      plt.savefig(os.path.join(self.plot_dir, "2D-softmax_decision_boundary.png"), dpi=150)
      plt.show()
  


    elif self.M ==3 and self.C==2:
      #create axes for plots
      fig = plt.figure()
      ax = fig.add_subplot(111, projection = "3d")
      #axes
      w=self.weights
      x_min, x_max = self.X[:, 0].min() - 1, self.X[:,0].max()+1
      y_min, y_max = self.X[:, 1].min() - 1, self.X[:,1].max()+1

      x = np.linspace(x_min,x_max,100)
      y = np.linspace(y_min,y_max,100)

      X,Y = np.meshgrid(x,y)
      xx = X.ravel()
      yy = Y.ravel()

      Z1 = (-1/(w[3,0]-w[3,1]))* ( xx* (w[1,0]-w[1,1]) + yy*(w[2,0]-w[2,1]) )

      #scatter
      for i in range(self.C):
        class_points = self.X[self.T[:, i] == 1]
        ax.scatter(class_points[:,0],class_points[:,1],class_points[:,2], label=f"Class {i}")
      
      ax.plot_surface(X,Y,Z1.reshape(X.shape), alpha=0.2, color= "red")
      plt.savefig(os.path.join(self.plot_dir, "3D_softmax_decision_boundary_plot_2_classes.png"))
      plt.show()

    elif self.M ==3 and self.C==3:
      #create axes for plots
      fig = plt.figure()
      ax = fig.add_subplot(111, projection = "3d")
      #axes
      w=self.weights
      x_min, x_max = self.X[:, 0].min() - 1, self.X[:,0].max()+1
      y_min, y_max = self.X[:, 1].min() - 1, self.X[:,1].max()+1

      x = np.linspace(x_min,x_max,100)
      y = np.linspace(y_min,y_max,100)

      X,Y = np.meshgrid(x,y)
      xx = X.ravel()
      yy = Y.ravel()
      #added this bit just for testing
      Z1 = (-1/(w[3,0]-w[3,1]))* ( xx* (w[1,0]-w[1,1]) + yy*(w[2,0]-w[2,1]) )
      Z2 = (-1/(w[3,2]-w[3,1]))* ( xx* (w[1,2]-w[1,1]) + yy*(w[2,2]-w[2,1]) )
      Z3 = (-1/(w[3,2]-w[3,0]))* ( xx* (w[1,2]-w[1,0]) + yy*(w[2,2]-w[2,0]) )
      
      ax.plot_surface(X,Y,Z1.reshape(X.shape), alpha=0.2, color= "black")
      ax.plot_surface(X,Y,Z2.reshape(X.shape), alpha=0.2, color= "black")
      ax.plot_surface(X,Y,Z3.reshape(X.shape), alpha=0.2, color= "black")

      #scatter
      for i in range(self.C):
        class_points = self.X[self.T[:, i] == 1]
        ax.scatter(class_points[:,0],class_points[:,1],class_points[:,2], label=f"Class {i}")

      plt.savefig(os.path.join(self.plot_dir, "3D_softmax_decision_boundary_plot_3_classes.png"))
      plt.show()

    elif self.M ==3 and self.C==4:
      #create axes for plots
      fig = plt.figure()
      ax = fig.add_subplot(111, projection = "3d")
      #axes
      w=self.weights
      x_min, x_max = self.X[:, 0].min() - 1, self.X[:,0].max()+1
      y_min, y_max = self.X[:, 1].min() - 1, self.X[:,1].max()+1

      x = np.linspace(x_min,x_max,100)
      y = np.linspace(y_min,y_max,100)

      X,Y = np.meshgrid(x,y)
      xx = X.ravel()
      yy = Y.ravel()

      Z1 = (-1/(w[3,0]-w[3,1]))* ( xx* (w[1,0]-w[1,1]) + yy*(w[2,0]-w[2,1]) )
      Z2 = (-1/(w[3,2]-w[3,1]))* ( xx* (w[1,2]-w[1,1]) + yy*(w[2,2]-w[2,1]) )
      Z3 = (-1/(w[3,2]-w[3,0]))* ( xx* (w[1,2]-w[1,0]) + yy*(w[2,2]-w[2,0]) )
      Z4 = (-1/(w[3,2]-w[3,0]))* ( xx* (w[1,2]-w[1,0]) + yy*(w[2,2]-w[2,0]) )

      
      ax.plot_surface(X,Y,Z1.reshape(X.shape), alpha=0.2, color= "black")
      ax.plot_surface(X,Y,Z2.reshape(X.shape), alpha=0.2, color= "black")
      ax.plot_surface(X,Y,Z3.reshape(X.shape), alpha=0.2, color= "black")
      ax.plot_surface(X,Y,Z4.reshape(X.shape), alpha=0.2, color= "black")

      #scatter
      for i in range(self.C):
        class_points = self.X[self.T[:, i] == 1]
        ax.scatter(class_points[:,0],class_points[:,1],class_points[:,2], label=f"Class {i}")
      
      plt.savefig(os.path.join(self.plot_dir, "3D__softmax_decision_boundary.png"))
      plt.show()
    elif self.M == 3 and self.C !=3:
      print("Decision surface plottingin 3D Only works for 3 classes so far")
    else:
      print("Not implemented for this number of features")