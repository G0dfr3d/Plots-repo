from week4_classifications.activation_experiments import weights_init_experiment

import numpy as np
import matplotlib.pyplot as plt
import os

directory = os.path.join("week4_classifications", "plots", "classification_plots")
os.makedirs(directory, exist_ok=True)

relu_predictions, sigmoid_predictions, std_dev_list = weights_init_experiment(cube_size=10, num_experiments=50)

plt.figure()
plt.plot(std_dev_list, relu_predictions, label = "relu", color='red')
plt.plot(std_dev_list, sigmoid_predictions, label = "sigmoid", color='blue')
plt.xlabel('Initialised Weights Standard Deviation')
plt.ylabel('Prediction accuracy')
plt.title('Prediction accuracy vs Initialised Weights Standard Deviation')
plt.legend()
path  = os.path.join(directory, 'prediction_accuracy_vs_weight_init_std_dev.png')
plt.savefig(path)
plt.show()
plt.close()