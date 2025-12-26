from itertools import product
import numpy as np
def cubic_noise(n_samples = 1000, std_dev = 0.5, seed=42, cube_size = 1):
  vertices = np.array(list(product([0,1], repeat=3))) # lists all the coordinates of each  point of a 1x1 cube
  vertices = vertices*cube_size

  samples_per_class = n_samples//8
  n_samples = samples_per_class*8  #ensures divisibility

  X = np.zeros((n_samples,3))
  labels = np.zeros(n_samples,dtype=int)
  rng = np.random.default_rng(seed)
  noise = rng.normal(loc=0, scale = std_dev, size = (n_samples,3))


  for i in range(len(vertices)): # 
    X[samples_per_class*i:samples_per_class*(i+1)] = vertices[i]
    labels[samples_per_class*i:samples_per_class*(i+1)] = i
  
  X = X + noise

  # Shuffle both X and labels in the same way
  indices = rng.permutation(n_samples)
  X = X[indices]
  labels = labels[indices]

  return X, labels