import os
import numpy as np
import matplotlib.pyplot as plt
from week3.perceptron.perceptron import Perceptron
from week3.generate_data import generate_data

plot_dir = os.path.join("perceptron_plots")
os.makedirs(plot_dir, exist_ok=True) 

#prediction test
def perceptron_std_experiment(num_features = 5):
  N=50
  std_list = []
  accuracy_list = []

  for i in range(N):
    rng = np.random.default_rng()
    train_seed = rng(0,N*10) # '*10' is there to reduce the likelihood of the same seed being generated
    test_seed = rng(0,N*10)
    X_train,T_train,labels_train, centres = generate_data(n_samples=100, n_features=num_features, n_classes=2, std=i*0.5, seed=train_seed, is_perceptron=True)

    X_test ,T_test,labels_test, _ = generate_data(n_samples=100, n_features=num_features, n_classes=2, std=i*0.5, seed= test_seed,centres=centres, is_perceptron=True)

    perceptron1 = Perceptron(X=X_train, target= T_train)
    perceptron1.fit()

    pred_labels = perceptron1.predict(X_test) 
    true_labels = T_test
    accuracy = perceptron1.calc_accuracy(pred_labels=pred_labels,true_labels=true_labels)

    std_list.append(i*0.5)
    accuracy_list.append(accuracy)
  return np.array(std_list), np.array(accuracy_list)

def perceptron_num_samples_experiment(num_features=5):
  M=50
  num_samples_list = []
  accuracy_list = []

  for i in range(M):

    X_train,T_train,labels_train, centres = generate_data(n_samples=5*i+5, n_features=num_features, n_classes=2, std=5, seed=42, is_perceptron=True)

    X_test ,T_test,labels_test, _ = generate_data(n_samples=5*i+5, n_features=num_features, n_classes=2, std=5, seed= i+M,centres=centres, is_perceptron=True)

    perceptron1 = Perceptron(X=X_train, target= T_train)
    perceptron1.fit()

    pred_labels = perceptron1.predict(X_test) 
    true_labels = T_test
    accuracy = perceptron1.calc_accuracy(pred_labels=pred_labels,true_labels=true_labels)

    num_samples_list.append(5*i)
    accuracy_list.append(accuracy)
  
  return np.array(num_samples_list), np.array(accuracy_list)

