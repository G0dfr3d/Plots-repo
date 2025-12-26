import os
import numpy as np
import matplotlib.pyplot as plt

from week3.perceptron.perceptron import Perceptron
from week3.generate_data import generate_data



plot_dir = os.path.join("perceptron_plots")
os.makedirs(plot_dir, exist_ok=True) 

#plot test
X,target,labels,_ =generate_data(n_samples=100, n_features=3, n_classes=2,std=8, seed=10000, is_perceptron=True)

perceptron = Perceptron(X, target)

perceptron.fit(weight_tolerance=.0001, max_iter=3)
perceptron.plot_error()
perceptron.plot_decision_boundary() 

#prediction test
N=50
std_accuracy_list = []

for i in range(N):
  rng = np.random.default_rng()
  train_seed = rng(0,N*10) # '*10' is there to reduce the likelihood of the same seed being generated
  test_seed = rng(0,N*10)
  X_train,T_train,labels_train, centres = generate_data(n_samples=100, n_features=7, n_classes=2, std=i*0.5, seed=train_seed, is_perceptron=True)

  X_test ,T_test,labels_test, _ = generate_data(n_samples=100, n_features=7, n_classes=2, std=i*0.5, seed= test_seed,centres=centres, is_perceptron=True)

  perceptron1 = Perceptron(X=X_train, target= T_train)
  perceptron1.fit()

  pred_labels = perceptron1.predict(X_test) 
  true_labels = T_test
  accuracy = perceptron1.calc_accuracy(pred_labels=pred_labels,true_labels=true_labels)

  std_accuracy_list.append([accuracy,i*0.5])

std_accuracy_list = np.array(std_accuracy_list)
plt.plot(std_accuracy_list[:,1],std_accuracy_list[:,0])
plt.xlabel("Standard Deviation")
plt.ylabel("Accuracy")
save_path1 = os.path.join(plot_dir,"std_accuracy_vs_std_plot.png")
plt.savefig(save_path1)
plt.show()

M=50
sample_accuracy_list = []
for i in range(M):

  X_train,T_train,labels_train, centres = generate_data(n_samples=5*i+5, n_features=7, n_classes=2, std=5, seed=42, is_perceptron=True)

  X_test ,T_test,labels_test, _ = generate_data(n_samples=5*i+5, n_features=7, n_classes=2, std=5, seed= i+M,centres=centres, is_perceptron=True)

  perceptron1 = Perceptron(X=X_train, target= T_train)
  perceptron1.fit()

  pred_labels = perceptron1.predict(X_test) 
  true_labels = T_test
  accuracy = perceptron1.calc_accuracy(pred_labels=pred_labels,true_labels=true_labels)

  sample_accuracy_list.append([accuracy,5*i])

sample_accuracy_list = np.array(sample_accuracy_list)
plt.plot(sample_accuracy_list[:,1],sample_accuracy_list[:,0])
plt.xlabel("Number of samples")
plt.ylabel("Accuracy")
save_path2 = os.path.join(plot_dir, "perceptron_accuracy_vs_num_of_samples.png")
plt.show()