import numpy as np
import matplotlib.pyplot as plt

# W is a 1xrow_length matrix where each element is a weight 
def generate_data(matrix_height=5,matrix_width=5, mean=0, std_dev=0.1):
  #weight vector
  W = np.random.rand(matrix_width, 1)
  W=np.asarray(W).flatten()


  X = np.random.rand(matrix_height,matrix_width-1) # generates X
  bias = np.ones((matrix_height,1))
  X_mod = np.hstack((bias,X))

  Y=  X_mod@W #i think this is how you multiply matrices in numpy

  #adding noise to Y
  Y= Y + np.random.normal(mean, std_dev, matrix_height)

  return X,Y,W
