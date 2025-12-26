from week4_classifications.ffnn import FeedForwardNeuralNetwork
from week4_classifications.ffnn2 import FeedForwardNeuralNetwork2 # doesnt do any validation
from week4_classifications.generate_data import cubic_noise
import numpy as np 
import matplotlib.pyplot as plt
import os

def activation_experiments_rand(cube_size = 3, num_experiments = 50, num_hidden_neurons = 10, max_iter = 200):
# Create data
  results = []
  relu_total = 0
  sigmoid_total = 0

  for exp in range(num_experiments):
    print(f"running experiment: {exp+1}")

    rng = np.random.default_rng()
    train_seed = int(rng.integers(0, 10000))
    test_seed  = int(rng.integers(0, 10000))
    X,labels = cubic_noise(n_samples = 800, std_dev = 0.1, seed = train_seed, cube_size =  cube_size) #Nose ensures each time a differnt noise is generated

    # Create models
    ffnn_relu = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons=num_hidden_neurons, n_classes=8, weights_std_dev=0.1,activation = 'relu')
    ffnn_sigmoid = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons=num_hidden_neurons, n_classes=8, weights_std_dev=0.1, activation = "sigmoid")

    #train models
    relu_fit = ffnn_relu.fit(learning_rate=0.01, max_iter=max_iter)
    sigmoid_fit = ffnn_sigmoid.fit(learning_rate=0.01, max_iter=max_iter)

    # Now generate test data 
    X_test, labels_test = cubic_noise(n_samples=400, std_dev=0.4, seed = test_seed, cube_size = cube_size)
    #compare the predictions between the models 

    relu_pred = ffnn_relu.predict(X = X_test, labels = labels_test)
    sigmoid_pred = ffnn_sigmoid.predict(X = X_test, labels = labels_test)

    relu_total += relu_pred
    sigmoid_total += sigmoid_pred

    results.append({'Experiment' : exp+1,
                    'ReLU_Prediction_Accuracy': relu_pred,
                    'Sigmoid_Prediction_Accuracy': sigmoid_pred
                    })
  
  sigmoid_mean = sigmoid_total / num_experiments
  relu_mean = relu_total / num_experiments

  return results, relu_mean, sigmoid_mean

# !!!! remove the hash in line 181 in file ffnn


script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir = os.path.join(script_dir,"plots")
os.makedirs(plot_dir, exist_ok=True)

# Create data
cube_size = 3
def max_iter_experiment(cube_size = 3, num_experiments = 50, num_hidden_neurons = 10):
  relu_accuracy = []
  sigmoid_accuracy = []
  num_iteration = []
  for i in range(num_experiments): 
    print(f"experiment: {i}/{num_experiments}")
    max_iter=50*(i+1)

    #generate random seeds
    rng = np.random.default_rng()
    train_seed = int(rng.integers(0,2000))
    test_seed = int(rng.integers(0,2000))

    #create data and feed into models
    X, labels = cubic_noise(n_samples=1000, std_dev=0.5, seed= train_seed, cube_size=cube_size)
    ffnn_relu = FeedForwardNeuralNetwork2(input_data=X, labels=labels, weights_std_dev=0.1, n_hidden_neurons=num_hidden_neurons, n_classes=8,activation="relu")
    ffnn_sigmoid = FeedForwardNeuralNetwork2(input_data=X, labels=labels, weights_std_dev=0.1, n_hidden_neurons=num_hidden_neurons, n_classes=8, activation="sigmoid")

    #train data
    ffnn_relu.fit(max_iter=max_iter)
    ffnn_sigmoid.fit(max_iter=max_iter)

    #create test data
    X_test, labels_test = cubic_noise(n_samples=400, std_dev=0.45, seed= test_seed, cube_size=cube_size)
    relu_pred = ffnn_relu.predict(X=X_test, labels=labels_test)
    sigmoid_pred = ffnn_sigmoid.predict(X=X_test, labels=labels_test)

    relu_accuracy.append(relu_pred)
    sigmoid_accuracy.append(sigmoid_pred)
    num_iteration.append(max_iter)


  relu_accuracy = np.array(relu_accuracy)
  sigmoid_accuracy = np.array(sigmoid_accuracy)
  num_iterations = np.array(num_iteration)

  return relu_accuracy, sigmoid_accuracy, num_iterations



def hidden_neurons_experiment(cube_size = 10, max_iter = 200):
  data_std_dev = 1 
  cube_size = 10
  n_classes = 8 
  std_dev = data_std_dev
  relu_predictions = []
  sigmoid_predictions = []
  hidden_neurons_list = []
  length =100
  for i in range(length):
    print(f"running experiment: {i+1} out of {length}")
    hidden_neurons = i+1
    #random seed generator
    rng = np.random.default_rng()
    train_seed = rng.integers(0,1000)
    test_seed = rng.integers(0,1000)
    #create training data and test data
    X, labels = cubic_noise(n_samples = 400, std_dev = data_std_dev, seed= train_seed, cube_size=cube_size)
    X_test, labels_test = cubic_noise(n_samples = 400, std_dev = data_std_dev*1.1 , seed= test_seed, cube_size=cube_size)

    #create models
    relu_ffnn = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons= hidden_neurons, n_classes=n_classes, weights_std_dev= std_dev, activation = "relu" )
    sigmoid_ffnn = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons= hidden_neurons, n_classes=n_classes, weights_std_dev= std_dev, activation = "sigmoid" )

    #train models
    relu_ffnn.fit(max_iter=max_iter)
    sigmoid_ffnn.fit(max_iter=max_iter)

    #predict using models, the predict method returns the accuracies from the predictions
    pred_relu = relu_ffnn.predict(X_test,labels_test)
    pred_sigmoid = sigmoid_ffnn.predict(X_test,labels_test)

    #add to our lists
    relu_predictions.append(pred_relu)
    sigmoid_predictions.append(pred_sigmoid)
    hidden_neurons_list.append(hidden_neurons)

  #convert to arrays
  relu_predictions = np.array(relu_predictions)
  sigmoid_predictions = np.array(sigmoid_predictions)
  hidden_neurons_list = np.array(hidden_neurons_list)

  return relu_predictions, sigmoid_predictions, hidden_neurons_list

def weights_init_experiment(num_experiments = 50, cube_size = 10 ):
  n_classes = 8 
  relu_predictions = []
  sigmoid_predictions = []
  std_dev_list = []
  for i in range(num_experiments):
    print(f"running experiment: {i+1} / {num_experiments}")
    std_dev = 0.02*(i+1)
    #random seed generator
    rng = np.random.default_rng()
    train_seed = rng.integers(0,1000)
    test_seed = rng.integers(0,1000)
    #create training data and test data
    X, labels = cubic_noise(n_samples = 400, std_dev = 1, seed= train_seed, cube_size=cube_size)
    X_test, labels_test = cubic_noise(n_samples = 400, std_dev = 1.2 , seed= test_seed, cube_size=cube_size)

    #create models
    relu_ffnn = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons= 50, n_classes=n_classes, weights_std_dev= std_dev, activation = "relu" )
    sigmoid_ffnn = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons= 50, n_classes=n_classes, weights_std_dev= std_dev, activation = "sigmoid" )

    #train models
    relu_ffnn.fit(max_iter=1000)
    sigmoid_ffnn.fit(max_iter=1000)

    #predict using models, the predict method returns the accuracies from the predictions
    pred_relu = relu_ffnn.predict(X_test,labels_test)
    pred_sigmoid = sigmoid_ffnn.predict(X_test,labels_test)

    #add to our lists
    relu_predictions.append(pred_relu)
    sigmoid_predictions.append(pred_sigmoid)
    std_dev_list.append(std_dev)

  #convert to arrays
  relu_predictions = np.array(relu_predictions)
  sigmoid_predictions = np.array(sigmoid_predictions)
  std_dev_list = np.array(std_dev_list)

  return relu_predictions, sigmoid_predictions, std_dev_list
