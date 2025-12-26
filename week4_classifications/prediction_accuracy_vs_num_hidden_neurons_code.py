from week4_classifications.activation_experiments import hidden_neurons_experiment
import matplotlib.pyplot as plt
import os

directory = os.path.join("week4_classifications", "plots", "classification_plots")
os.makedirs(directory, exist_ok=True)

#varies the number of hidden neurons and works out the accuracies
#from 10 to 100
relu_predictions, sigmoid_predictions, hidden_neurons_list = hidden_neurons_experiment(cube_size=10, max_iter=200)

plt.figure()
plt.plot(hidden_neurons_list, relu_predictions, label = "relu", color='red')
plt.plot(hidden_neurons_list, sigmoid_predictions, label = "sigmoid", color='blue')
plt.xlabel('Number of hidden neurons')
plt.ylabel('Prediction accuracy')
plt.legend()
plt.title('Prediction accuracy vs Number of hidden neurons')
path  = os.path.join(directory, 'prediction_accuracy_vs_num_hidden_neurons.png')
plt.savefig(path)
plt.show()
plt.close()