import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

class TF_Softmax:
  def __init__(self, X,T, regularisation_const=.001,weights_std_dev = 0.1):
    self.X = X
    self.T = T
    self.N = X.shape[0] # number of data points
    self.M = X.shape[1] # number of features
    self.C = T.shape[1] #number of classes
    
    self.X_mod = np.hstack((np.ones((self.N,1)),X))
    self.X_mod = tf.convert_to_tensor(self.X_mod, dtype=tf.float32)
    self.T = tf.convert_to_tensor(self.T,dtype=tf.float32)
    self.W = tf.Variable(tf.random.normal([self.M+1,self.C], stddev=weights_std_dev))
    self.loss_list = []
    self.loss = tf.keras.losses.CategoricalCrossentropy()
    self.regulariser = tf.keras.regularizers.l2(regularisation_const)

  def fit(self,learning_rate=0.01, max_iter=500):
    for i in range(max_iter):
      with tf.GradientTape() as tape:
        logits = tf.matmul(self.X_mod,self.W)
        Y = tf.nn.softmax(logits)
        loss = self.loss(self.T,Y)
        reg_loss = self.regulariser(self.W[1:,:])
        total_loss = loss + reg_loss
      gradient = tape.gradient(total_loss,self.W)
      self.W.assign_sub(gradient*learning_rate)
      self.loss_list.append(loss) #exluding the loss added due to weight
    return f"weight: {self.W}"

  def predict(self,X):
    X_mod = np.hstack((np.ones((X.shape[0],1)),X))
    X_mod = tf.convert_to_tensor(X_mod, dtype=tf.float32)
    logits = tf.matmul(X_mod,self.W)
    Y = tf.nn.softmax(logits)
    pred_labels = tf.argmax(Y,axis=1).numpy()
    return pred_labels
  
  def calc_accuracy(self,true_labels,pred_labels): #true_labels should come from the predict method
    return np.mean(true_labels == pred_labels)
  
  def plot_loss(self):
    self.loss_list = np.array(self.loss_list)
    length = len(self.loss_list)
    plt.plot(np.arange(0,length,1), self.loss_list, label= "tf_loss")
    plt.title('loss over iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.show()
  