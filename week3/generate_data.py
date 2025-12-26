import numpy as np
from sklearn.datasets import make_blobs
def generate_data(n_samples = 100, n_features = 5, n_classes= 2, std=1, seed=0,centres=None,is_perceptron=False  ):
  # labels is a 1D array of shape (n_samples,) where each element tells you which class the sample belongs to , if n classes then labels will have values from 0 to n_classes-1

  # X is an array with shape (n_samples, n_features) where each row is is data point and each column is a feature
  rng = np.random.RandomState(seed)

  if centres is None:
      centres = rng.uniform(-10, 10, size=(n_classes, n_features))
  else:
      centres = np.array(centres)

  X, labels = make_blobs(
    n_samples=n_samples, 
    centers=centres, 
    n_features=n_features,
    cluster_std=std, 
    random_state=seed)
  
  # convert labels to one-hot encoding, such that T is n samples long and for each row, the column that is equal to 1 corresponds to the class of the sample

  if is_perceptron==True:
    if n_classes !=2:
       raise ValueError("For perceptron, n_classes must be 2")
    target = np.where(labels==0,-1,1)
    return X, target, labels, centres
  else:
    T = np.zeros((n_samples, n_classes))
    T[np.arange(0,n_samples,1), labels] =1 
    T[T==0]=-1
    return X, T, labels, centres