import numpy as np
import matplotlib.pyplot as plt
from week4_classifications.ffnn import FeedForwardNeuralNetwork
from week4_classifications.generate_data import cubic_noise
import os

make_dir = os.path.join("week4_classifications", "plots", "classification_plots", "sigmoid_loss_curves")
os.makedirs(make_dir, exist_ok=True)

rng = np.random.default_rng()
test_seed = rng.integers(0,100)

for i in range(20):
  print(f"experiment {i+1} of 20")
  rng=np.random.default_rng()
  train_seed = rng.integers(0,1000)
  test_seed = rng.integers(0,100)

  X, labels = cubic_noise(n_samples=800, std_dev=0.5, seed=train_seed, cube_size=2)
  X_test,labels_test = cubic_noise(n_samples=800, std_dev=0.53, seed=test_seed, cube_size=2)

  relu_ffnn = FeedForwardNeuralNetwork(X,labels,n_hidden_neurons=20,n_classes=8, weights_std_dev=0.15, activation="relu")
  sigmoid_ffnn = FeedForwardNeuralNetwork(X,labels, n_hidden_neurons=20, n_classes=8, weights_std_dev=0.15, activation='sigmoid')

  relu_ffnn.fit(max_iter=2000)
  sigmoid_ffnn.fit(max_iter=2000)
  relu_val_his = relu_ffnn.plot_validation_scores()
  sigmoid_val_his = sigmoid_ffnn.plot_validation_scores()
      
 







