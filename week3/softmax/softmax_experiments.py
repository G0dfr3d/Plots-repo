import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from week3.softmax.tf_softmax import TF_Softmax
from week3.softmax.softmax import Softmax
from week3.generate_data import generate_data
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir = os.path.join(script_dir,"softmax_plots")
os.makedirs(plot_dir, exist_ok=True)

def classes_and_samples__experiment(class_range = 10, sample_range = 100):
  n_classes = np.arange(2,class_range+2,2)
  n_samples = np.arange(50,sample_range+1,25)

  nC,nS = np.meshgrid(n_classes,n_samples) 
  length = len(nC.ravel())

  n_features = 5
  std = 12
  reg_const = 0.01
  max_iter = 50

  my_accuracy_record = []
  tf_accuracy_record = []
  for i in range(length):
    rng = np.random.default_rng()
    train_seed = rng.integers(0,length)
    test_seed = rng.integers(length,length*2)

    n_class = int(nC.ravel()[i])
    n_sample = int(nS.ravel()[i])

    X,T,labels,centres=generate_data(n_samples= n_sample , n_features = n_features, n_classes = n_class, std = std, seed =train_seed)

    X_test,T_test,labels_test,_=generate_data(n_samples= n_sample, n_features = n_features, n_classes = n_class , std = std, seed = test_seed, centres = centres)

    #My model's Prediction
    my_softmax = Softmax(X, T, regularisation_const=reg_const)
    my_softmax.fit(max_iter=max_iter)
    my_pred_labels = my_softmax.predict(X_test)
    my_accuracy=my_softmax.calc_accuracy(true_labels=labels_test,pred_labels= my_pred_labels)
    my_accuracy_record.append(my_accuracy)

    #Tensorflow prediction
    tf_softmax = TF_Softmax(X,T, regularisation_const=reg_const)
    tf_softmax.fit(max_iter=50)
    tf_pred_labels = tf_softmax.predict(X_test)
    tf_accuracy=tf_softmax.calc_accuracy(true_labels=labels_test,pred_labels= tf_pred_labels)
    tf_accuracy_record.append(tf_accuracy)

  my_accuracy_record = np.array(my_accuracy_record).reshape(nC.shape)
  tf_accuracy_record = np.array(tf_accuracy_record).reshape(nC.shape)

  fig = plt.figure()
  ax = fig.add_subplot(111, projection='3d')
  my_surf = ax.plot_surface(nC,nS,my_accuracy_record, alpha = 0.7, cmap = "inferno")
  tf_surf = ax.plot_surface(nC,nS,tf_accuracy_record, alpha = 0.7, cmap = "YlGn")
  ax.set_xlabel("Number of Classes")
  ax.set_ylabel("Number of Samples")
  ax.set_zlabel("Accuracy of Predictions")

  legend_handles = [
    Line2D([0],[0], color='red',label= 'My Softmax Accuracy'),
    Line2D([0],[0], color='green',label= 'TF Softmax Accuracy')
  ]
  ax.legend(handles=legend_handles)

  path=os.path.join(plot_dir,'TF_vs_my_model_comparison.png')
  plt.savefig(path)
  plt.show()

