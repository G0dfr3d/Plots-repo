import torch.nn as nn

class TorchNeuralNetwork(nn.Module):
  def __init__(self, input_size, hidden_size, classes_size):
    super(TorchNeuralNetwork, self).__init__()
    self.lin1 = nn.Linear(input_size, hidden_size)
    self.relu = nn.ReLU()
    self.lin2 = nn.Linear(hidden_size, classes_size)
  
  def forward(self,X):
    output = self.lin1(X)
    output = self.relu(output)
    output = self.lin2(output)
    return output
