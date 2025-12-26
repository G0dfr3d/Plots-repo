# !!!! remove the hash in line 181 in file ffnn
import pandas as pd
from week4_regression.ffnn_regression import FeedForwardNeuralNetworkRegression
from week4_regression.generate_data import generate_complex_data 
import os
import numpy as np 
path = os.path.join("week4_regression", "plots", "activations_avg_accuracies")
os.makedirs(path, exist_ok=True)

# Create data
experiments = 100
n_samples = 400
n_hidden_neurons = 50
results = []

for exp in range(experiments):
  print(f"running experiment: {exp+1}")

  X,y = generate_complex_data(n_samples=n_samples)

  # Create models
  ffnn_relu = FeedForwardNeuralNetworkRegression(input_data=X, output=y, n_hidden_neurons=n_hidden_neurons, weights_std_dev=0.2, activation='relu')
  ffnn_sigmoid = FeedForwardNeuralNetworkRegression(input_data=X, output=y, n_hidden_neurons=n_hidden_neurons, weights_std_dev=0.2, activation='sigmoid')

  #train models
  relu_fit = ffnn_relu.fit(learning_rate=0.001, max_iter=1000)
  sigmoid_fit = ffnn_sigmoid.fit(learning_rate=0.001, max_iter=1000)

  # Now generate test data 
  X_test, y_test = generate_complex_data(n_samples=300)
  #compare the predictions between the models 

  relu_pred = ffnn_relu.predict(X_test, y_test)
  simgoid_pred = ffnn_sigmoid.predict(X_test, y_test)

  results.append({'Experiment' : exp+1,
                  'ReLU_Prediction_error': relu_pred,
                  'Sigmoid_Prediction_Accuracy %': simgoid_pred
                  })
  
#convert results to datafram and save as csv
df = pd.DataFrame(results)
df.to_csv(os.path.join(path,"activations_validation_tests_and_prediction_accuracies.csv"))

print("All experiments completed. ")