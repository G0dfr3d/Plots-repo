import torch
import numpy as np
import matplotlib.pyplot as plt
import math
import os
import time 
from week4_classifications.comparison_with_pytorch.pytorch_model import TorchNeuralNetwork
from week4_classifications.ffnn import FeedForwardNeuralNetwork
from week4_classifications.generate_data import cubic_noise

directory = os.path.join("week4_classifications", "comparison_with_pytorch", "plots")
os.makedirs(directory, exist_ok=True)
num_epoch = 2000 # this is for pytorch's training loop

# testing
test_hidden_layer = True
test_standard_deviation = False
test_weight_initialisation = False

if test_hidden_layer + test_standard_deviation + test_weight_initialisation > 1:
  raise ValueError("You can carry out only one test at a time")
elif test_hidden_layer + test_standard_deviation + test_weight_initialisation < 0:
  raise ValueError("You must carry out a test")

#general training parameters
n_samples_train = 800
n_samples_test = 200
learning_rate = 0.01
length = 100

pt_time_list = []
custom_time_list = []
pt_iterations_list = [] #iterations to convergence
custom_iterations_list = [] #iterations to convergence
custom_accuracy_list = []
pt_accuracy_list = []
param_list = [] # parameter corresponds to the test you are taking i.e (std dev, number of hidden layers, weight initialisation)

avg_initial_loss = math.inf # For pytorch model, this is the average loss over the first 10, this is used to fairly measure the convergence.

for i in range(length):
  print(f"Running test {i+1}/{length}")
  # generate random seeds
  rng = np.random.default_rng()
  train_seed = rng.integers(0,1000)
  test_seed = rng.integers(0,1000)

  #possible tests
  n_hidden_neurons = 10*(i+1) if test_hidden_layer==True else 20
  data_std_dev = 0.5*(i+1) if test_standard_deviation==True else 0.5
  weight_init_noise = 0.1*(i+1) if test_weight_initialisation == True else 0.1

  #generate data
  X, y = cubic_noise(n_samples=n_samples_train, 
                     std_dev= data_std_dev, 
                     seed=train_seed, cube_size=10)
  X_test, y_test = cubic_noise(n_samples=n_samples_test, std_dev=data_std_dev + 0.1, seed=test_seed, cube_size=10)

  X_tensor = torch.tensor(X, dtype = torch.float32)
  X_test_tensor = torch.tensor(X_test, dtype = torch.float32)

  # train data
  custom_model = FeedForwardNeuralNetwork(input_data = X,labels= y,
                                           n_hidden_neurons = n_hidden_neurons,
                                             n_classes= 8,
                                             weights_std_dev= weight_init_noise,
                                               activation="relu")
  #train model
  custom_model_start = time.time()
  custom_model.fit(learning_rate = learning_rate, max_iter=2000)
  custom_model_end = time.time()

  #calculate training results
  custom_accuracy = custom_model.predict(X_test, y_test)
  custom_time = custom_model_end - custom_model_start
  custom_convergence_iteration = custom_model.get_params()

  # CREATE MODEL
  pt_model = TorchNeuralNetwork(input_size = X.shape[1],
                                 hidden_size = n_hidden_neurons, 
                                 classes_size=8)
  optmiser = torch.optim.SGD(pt_model.parameters(), lr=learning_rate)
  criterion = torch.nn.CrossEntropyLoss()
  loss_list = []

  #train
  converged = False
  pt_start = time.time()
  pt_convergence_iteration = num_epoch
  for epoch in range(num_epoch):
    pt_y = pt_model(X_tensor)
    L = criterion(pt_y, torch.tensor(y, dtype=torch.long))
    if epoch<10:
      loss_list.append(L.item())
    elif epoch==10:
      avg_initial_loss = np.mean(loss_list)
    if epoch>10 and L.item() <= .3 * avg_initial_loss and not converged : 
      pt_convergence_iteration = epoch + 1
      converged = True

    L.backward()
    optmiser.step()
    optmiser.zero_grad()
  pt_end = time.time()

  # training results
  pt_accuracy = np.mean(torch.argmax(pt_y,dim=1).numpy() == y)
  pt_time = pt_end - pt_start

  #predict
  with torch.no_grad():
    pt_y_pred = pt_model(X_test_tensor)
    pt_y_pred = torch.argmax(pt_y_pred, dim=1).numpy() #converting into a 1D array,and
    pt_accuracy = np.mean( pt_y_pred == y_test)

  # deciding which test parameter to track 
  if test_hidden_layer:
    param_list.append(n_hidden_neurons)
  elif test_standard_deviation:
    param_list.append(data_std_dev)
  else :
    param_list.append(weight_init_noise)

  #tracking results
  pt_iterations_list.append(pt_convergence_iteration)
  custom_iterations_list.append(custom_convergence_iteration)
  pt_time_list.append(pt_time)
  custom_time_list.append(custom_time)
  pt_accuracy_list.append(pt_accuracy)
  custom_accuracy_list.append(custom_accuracy)

tests = np.array([test_hidden_layer, test_standard_deviation, test_weight_initialisation])
test_list = np.array(
            [
              [["Number of Hidden Neurons"],["hidden_neurons"]],
             [["Standard Deviation"],["std_dev"]],
             [["Weight Intialisation Noise"],["weight_init"]]
             ] 
             )
parameter = test_list[np.argmax(tests)]

plt.plot(param_list,pt_iterations_list, label ="pyTorch", color = "red")
plt.plot(param_list,custom_iterations_list, label ="Custom", color = "blue")
plt.xlabel(parameter[0])
plt.ylabel('Number of iterations for Convergence')
convergence_path = os.path.join(directory,f"convergence_comparison_varying_{parameter[1]}.png")
plt.legend()
plt.savefig(convergence_path)
plt.show()
plt.close()

plt.plot(param_list,pt_time_list, label ="pyTorch", color = "red")
plt.plot(param_list,custom_time_list, label ="Custom", color = "blue")
plt.xlabel(parameter[0])
plt.ylabel('Training Time')
plt.legend()
time_path = os.path.join(directory,f"speed_comparison_varying_{parameter[1]}.png")
plt.savefig(time_path)
plt.show()
plt.close()

plt.plot(param_list,pt_accuracy_list, label ="pyTorch", color = "red")
plt.plot(param_list,custom_accuracy_list, label ="Custom", color = "blue")
plt.xlabel(parameter[0])
plt.ylabel('Prediction acccuracy')
plt.legend()
accuracy_path = os.path.join(directory,f"accuracy_comparison_varying_{parameter[1]}.png")
plt.savefig(accuracy_path)
plt.show()
plt.close()