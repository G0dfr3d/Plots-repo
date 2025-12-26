import numpy as np
import matplotlib.pyplot as plt
import os
os.makedirs("week1",exist_ok=True)

# concern is X and y should i change Y_hat to a collumn vector?
class LinearRegressor2: 
  def __init__(self, X, Y_hat):
    #initialise W vector
    self.X=X
    self.Y_hat=np.asarray(Y_hat).flatten()

    self.n= self.X.shape[0] # height of X
  
    self.W = np.random.rand(self.X.shape[1]+1,) # column vector of random numbers
    # tracks the loss calculated before the training and then after each iteration during training
    self.loss_list =[]
    # tracks gradient and intercept for the purpose of plotting the loss surface, note we are only interested if matrix X contains only 1 feature 
    self.w0_list = [] # list of how the intercept is changes with each iteration
    self.w1_list = [] # list of how the slope is changed with each iteration

    if self.X.shape[0]!=len(self.Y_hat):
      raise ValueError("the size of matrix X and Y dont match")
    
    #X
    self.X_mod= np.hstack((np.ones((self.n,1)),self.X)) # adds a column of 1s to X and calls it X_mod (modified)

  
  def get_params(self):
    return self.W , self.loss_list, self.w0_list, self.w1_list
  
  # trains the model, dW_threshold is the minimum value each element in dW should have before it is acceptable 
  def fit(self, max_iterations=1000, weight_rate=0.01, dW_threshold=0.0001):

    self.loss_list.append(0.5*np.mean((self.Y_hat-self.X_mod@self.W)**2))

    if len(self.W)==2 :
      self.w0_list.append(self.W[0])
      self.w1_list.append(self.W[1])
    
    iterations = 0
    is_dW_known=False
    while is_dW_known == False or (not np.all(dW < dW_threshold) and iterations <= max_iterations): 
      self.Y = self.X_mod@self.W
      e = (self.Y_hat-self.Y)*(-1/self.n)
      dW = self.X_mod.T@e
      self.W-= weight_rate*dW

      loss = 0.5*np.mean((self.Y_hat-self.Y)**2)
      self.loss_list.append(loss)

      if len(self.W)==2:
        self.w0_list.append(self.W[0])
        self.w1_list.append(self.W[1])

      is_dW_known=True

    return f" W = {self.W}, dW = {dW}"
  # W should be the value returned from fit()
  def plot_regression(self):
    
    if len(self.W)==2:
      self.Y=self.X_mod@self.W
      plt.scatter(self.X,self.Y_hat, color='blue', label = 'Data')
      plt.plot(self.X,self.Y, color= 'red', label='regression line')
      plt.xlabel("x")
      plt.ylabel("y")
      plt.savefig("week1/regression-line-plot.png")
      plt.show()

    elif len(self.W)==3 :
      fig = plt.figure()
      ax = fig.add_subplot(111, projection='3d')
      ax.scatter(self.X[:,0], self.X[:,1], self.Y_hat,color='blue' , label='Data')
      ax.plot_trisurf(self.X[:,0],self.X[:,1], self.Y, color= 'red', label='regression line', alpha=0.8)
      ax.set_xlabel('x1 ')
      ax.set_ylabel('x2 ')
      ax.set_zlabel('Y')
      plt.savefig("week1/regression-line-plot.png")
      plt.show()
    else:
      print("plotting is not supported for this number of features, i.e the width of matrix X")

  #get the loss_list from get_params
  def plot_loss_curve(self):
    plt.plot(self.loss_list, label='loss function wrt to iterations')
    plt.xlabel('iterations')
    plt.ylabel('loss function')
    plt.savefig("week1/loss-function-plot.png")
    plt.show()

  def plot_loss_surface(self):
    if len(self.W)!=2:
      raise ValueError("sizes of X and Y are not suitable to create this plot")
    else:
      #surface plot parameters
      w1_max= self.w1_list[-1]
      w0_max= self.w0_list[-1]

      w1_values=np.linspace(w1_max-2,w1_max+2,100)
      w0_values=np.linspace(w0_max-2,w0_max+2,100)
      M,B=np.meshgrid(w1_values,w0_values)
      Z=np.zeros_like(M)

      for i in range(M.shape[0]):
        for j in range(M.shape[1]):
          y_3d= M[i,j]*self.X + B[i,j]
          Z[i,j]=np.mean(0.5*(self.Y_hat-y_3d)**2)

      #3d liine plot parameters
      m_list_clipped=[]
      b_list_clipped=[]
      loss_list_clipped =[]

      for i in range(len(self.w1_list)):
        if w1_max-2 <= self.w1_list[i] <= w1_max+2 and w0_max-2 <= self.w0_list[i] <= w0_max+2:
          m_list_clipped.append(self.w1_list[i])
          b_list_clipped.append(self.w0_list[i])
          loss_list_clipped.append(self.loss_list[i]) 

      fig=plt.figure()
      ax = fig.add_subplot(111, projection ='3d')
      surf = ax.plot_surface(M,B,Z,cmap='inferno', alpha= 0.5)
      fig.colorbar(surf)
      ax.plot(m_list_clipped,b_list_clipped,loss_list_clipped,color='red', linewidth=2 , label="Gradient Decent path")
      ax.set_xlabel("m")
      ax.set_ylabel("b")
      ax.set_zlabel('loss')
      ax.set_title("Loss function plot")
      plt.legend()
      plt.savefig("week1/loss_function_surface_plot.png")
      plt.show()

