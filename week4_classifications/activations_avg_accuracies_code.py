#from google.colab import data_table
from week4_classifications.generate_data import cubic_noise
from week4_classifications.activation_experiments import activation_experiments_rand
import os
import pandas as pd
script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir = os.path.join(script_dir,"plots")
os.makedirs(plot_dir, exist_ok=True)

#generates random sets of training and test data, trains them with relu and sigmoid activations, returns a table of the accuracy of their predictions
#please keep some of the parameter numbers low if you want a quick run time
results, relu_mean_pred, sigmoid_mean_pred = activation_experiments_rand(cube_size=3, num_experiments=50, num_hidden_neurons=10, max_iter=100)
  
#convert results to datafram and save as csv
df = pd.DataFrame(results)
df.to_csv(os.path.join(plot_dir,"activations_prediction_accuracies.csv"))

print("All experiments completed. ")
print(f"""ReLU mean prediction accuracy : {relu_mean_pred}
          Sigmoid mean prediction accuracy : {sigmoid_mean_pred}""")

#data_table.DataTable(df, include_index=False, num_rows_per_page=10)