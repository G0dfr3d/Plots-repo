#assumpption, the data is evenly divided between 2 classes

import numpy as np
import matplotlib.pyplot as plt

def normal_distribution(x,mean, std):
  return ( 1/(std*np.sqrt(2*np.pi)) ) * np.exp(-0.5*((x-mean)/std)**2)

#returns p(x_|Y)
def p_x_given_Y(data_point, mean_std_given_Y): #mean_std is a matrix, where each row contains a list containg the mean and std  
  product = 1
  for i in range(len(data_point)):
    product*=normal_distribution(data_point[i],mean_std_given_Y[i][0], mean_std_given_Y[i][1])
  return product


class BayesClassification:
  def __init__(self, data, expected_classes ):
    self.data = data
    self.expected_classes = expected_classes
    ''''''
    #They will be set up that this as well as x_Y1 are matrices that n_features wide and data points/2 tall
    self.x_Y0 = [] 
    self.x_Y1 = []
    #
    self.mean_std_given_Y0 = []
    self.mean_std_given_Y1 = []

#!!!! i am not sure if it is ok for me to append a list to an array
    for i in range(len(self.data)):
      if self.expected_classes[i] == 0:
        self.x_Y0.append(self.data[i])
      elif self.expected_classes[i]==1:
        self.x_Y1.append(self.data[i])
    self.x_Y0 = np.array(self.x_Y0)
    self.x_Y1 = np.array(self.x_Y1)
    
    for i in range(self.data.shape[1]):
      y0_column_i = self.x_Y0[:,i]
      y1_column_i = self.x_Y1[:,i]
      self.mean_std_given_Y0.append([np.mean(y0_column_i),np.std(y0_column_i)])
      self.mean_std_given_Y1.append([np.mean(y1_column_i),np.std(y1_column_i)])
    self.mean_std_given_Y0 = np.array(self.mean_std_given_Y0)
    self.mean_std_given_Y1 = np.array(self.mean_std_given_Y1)
  def get_params(self):
    return self.mean_std_given_Y0, self.mean_std_given_Y1
  
  def plot(self):
    if self.data.shape[1]==2:
      col1 = self.data[:,[0]]
      col2 = self.data[:,[1]]
      X_min,X_max = np.min(col1, axis=0) , np.max(col1, axis=0)
      Y_min,Y_max = np.min(col2, axis=0) , np.max(col2, axis=0)
      X,Y = np.meshgrid(np.linspace(X_min-.1,X_max+.1,100),np.linspace(Y_min-.1,Y_max+.1,100))

      #calculating the posterior probablities, p(y)=0.5
      p_x_given_y0 = normal_distribution(X.ravel(),self.mean_x1_y0,self.std_x1_y0)*normal_distribution(Y.ravel(), self.mean_x2_y0,self.std_x2_y0) #p(x_|y=0) = p(x_1|y=0)*p(x_2|y=0)
      p_x_given_y1 = normal_distribution(X.ravel(),self.mean_x1_y1, self.std_x1_y1)*normal_distribution(Y.ravel(), self.mean_x2_y1,self.std_x2_y1) #p(x_|y=1) = p(x_1|y=1)*p(x_2|y=1)
      p_x = 0.5*(p_x_given_y0 + p_x_given_y1)
      p_y = 0.5
      p_posterior_y0= p_y*p_x_given_y0/p_x #p(y=1|x_)
      p_posterior_y1= p_y*p_x_given_y1/p_x #p(y=0|x_)

      #scatter graph, color depends on the class
      plt.scatter(self.x_Y0[:,0],self.x_Y0[:,1],color='blue', label = 'Class 0')
      plt.scatter(self.x_Y1[:,0], self.x_Y1[:,1], color='red', label = 'Class 1')
      #boundary lines
      F = p_posterior_y0 - p_posterior_y1
      F= F.reshape(X.shape)
      plt.contour(X,Y,F, levels=[0], colors='black')
      #probablity heat map
      p_posterior_y1 = p_posterior_y1.reshape(X.shape)
      heat_map = plt.contourf(X,Y,p_posterior_y1, levels=100, alpha=0.5, cmap = 'inferno')
      plt.colorbar(heat_map, label = 'P(y=1|x)')
      plt.savefig("week2/naive-bayes-gaussian-map")
      plt.show()
    elif self.data.shape[1]==3:
      fig = plt.figure()
      ax = fig.add_subplot(111, projection='3d')
      col1 = self.data[:,[0]]
      col2 = self.data[:,[1]]
      #computing the decision boundary surface , p(y)=0.5 since its binary classification
      X_min,X_max = np.min(col1, axis=0) , np.max(col1, axis=0)
      Y_min,Y_max = np.min(col2, axis=0) , np.max(col2, axis=0)
      X1,X2 = np.meshgrid(np.linspace(X_min-.1,X_max+.1,100), np.linspace(Y_min-.1,Y_max+.1,100))
      grid = np.c_[X1.ravel(),X2.ravel()]

      mean_x3_given_y0= self.mean_std_given_Y0[2][0]
      std_x3_given_y0= self.mean_std_given_Y0[2][1]
      mean_x3_given_y1= self.mean_std_given_Y1[2][0]
      std_x3_given_y1= self.mean_std_given_Y1[2][1]

      X3 = (-1/(std_x3_given_y0-std_x3_given_y1))  * (std_x3_given_y1 *  std_x3_given_y0 * 
                                                      (sum([(grid[:][i]-self.mean_std_given_Y0[i][0])/(self.mean_std_given_Y0[i][1])] for i in range(len(self.data[1])-1))
                                                       -sum([(grid[:][i]-self.mean_std_given_Y1[i][0])/(self.mean_std_given_Y1[i][1])] for i in range(len(self.data[1])-1)))
                                                       -(std_x3_given_y0*mean_x3_given_y1 - std_x3_given_y1*mean_x3_given_y0))
      X3 = X3.reshape(X1.shape)

      ax.plot_surface(X1,X2,X3, alpha=0.5)

      #scatter graph, color depends on the class
      ax.scatter(self.x_Y0[:,0],self.x_Y0[:,1],self.x_Y0[:,2], color='blue', label = 'Class 0')
      ax.scatter(self.x_Y1[:,0], self.x_Y1[:,1],self.x_Y1[:,2], color='red', label = 'Class 1')
      
      plt.savefig("week2/3d-naive-bayes-gaussian-map")
      plt.show()
      
    else:
      raise ValueError("The data doesn't have the suitable dimensions for plotting")

  def predict(self,data_point):
    p_x_given_y1 = p_x_given_Y(data_point=data_point,mean_std_given_Y=self.mean_std_given_Y1)
    p_x_given_y0 = p_x_given_Y(data_point=data_point,mean_std_given_Y=self.mean_std_given_Y0)

    p_y=0.5
    p_x = 0.5*(p_x_given_y1 + p_x_given_y0)

    p_posterior_y1= p_y*p_x_given_y1/p_x
    p_posterior_y0 = p_y*p_x_given_y0/p_x
    
    if p_posterior_y1 >= p_posterior_y0:
      return "This model predicts class 1 with a probability of: ", p_posterior_y1
    else:
      return "This model predicts class 0 with a probability of: ", p_posterior_y0