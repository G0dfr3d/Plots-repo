# !!!! remove the hash in line 181 in file ffnn
from week4_classifications.activation_experiments import max_iter_experiment
import pandas as pd
import matplotlib.pyplot as plt
import os


script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir = os.path.join(script_dir,"plots")
os.makedirs(plot_dir, exist_ok=True)
# varies the number of iterations used in training and gives us a plot of the predictions against num of iterations
#pleae keep some of the parameters low for a faster run time
relu_accuracies, sigmoid_accuracies, num_iterations = max_iter_experiment(cube_size=3, num_experiments=50, num_hidden_neurons=10)

plt.plot(num_iterations, relu_accuracies, label='relu', color="red")
plt.plot(num_iterations, sigmoid_accuracies, label='sigmoid', color="blue")
plt.xlabel("maximum iterations")
plt.ylabel("Prediction Accuracy")
plt.legend()
plt.title("Accuracy vs max_iterations between ReLU and Sigmoid activation functions")
plt.savefig(os.path.join(plot_dir, "activation_predictions_vs_max_iterations.png"))
plt.show()










'''
python -m week4_classifications.activtion_predictions_vs_max_iterations_code
'''

