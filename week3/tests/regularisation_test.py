#This file tests the accuracy against the number of samples
import numpy as np
import matplotlib.pyplot as plt

import os 
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from generate_data import generate_data
from softmax.softmax import SoftMax

n=500

accuracy_list = []

for i in range(n):
  X_train,T_train,labels_train, centres = generate_data(n_samples=100, n_features=5, n_classes=3, std=5, seed=i)

  X_test ,T_test,labels_test, _ = generate_data(n_samples=100, n_features=5, n_classes=3, std=5, seed= n+i, centres=centres)

  softmax = SoftMax(X=X_train, T= T_train)
  softmax.train(regularisation_const=0.005*i)

  pred_labels = softmax.predict(X_test) 
  true_labels = np.argmax(T_test,axis=1)
  accuracy = softmax.calc_accuracy(pred_labels=pred_labels,true_labels=true_labels)
  accuracy_list.append([0.005*i,accuracy])

accuracy_list =np.array(accuracy_list)
accuracy_list.reshape((-1,2))
plt.plot(accuracy_list[:,0], accuracy_list[:,1])
plt.xlabel("regularisation constant")
plt.ylabel("accuracy")
plt.savefig("week3/plots/regularisation_accuracy")
plt.show()



