'''in this document x_ => vector x = [x1,x2]^T'''
import numpy as np
from sklearn.datasets import make_classification
from logistic_regression import LogisticRegressor
from naive_bayes_gaussian_classification import BayesClassification


n_samples = 100
n_features = 3

Z,expected = make_classification(n_samples=n_samples, n_features=n_features , n_informative=2, n_redundant=0, n_classes=2)

#Logistic Regression
logistic_regressor = LogisticRegressor(data=Z, expected_classes=expected)
logistic_regressor.fit()
weights= logistic_regressor.get_params()
logistic_regressor.plot()

#Naive Bayes Gaussian Classification
bayes_classification = BayesClassification(data=Z, expected_classes=expected)
#bayes_classification.plot()

#Test
test_data_point= np.array([[0.1,0.5,3]])
logistic_prediction=logistic_regressor.predict(test_data_point)
bayes_prediction=bayes_classification.predict(test_data_point)

#print(f"Logistic prediction:{logistic_prediction}, Bayesian prediction:{bayes_prediction} ")




