from week3.softmax.softmax import Softmax
from week3.generate_data import generate_data

X,T,labels,_=generate_data(n_samples=100, n_features=2, n_classes=4,std=3, seed=42)

softmax = Softmax(X, T)

softmax.fit(learning_rate=0.001, max_iter=200)

params=softmax.get_params()

softmax.plot_loss()
softmax.plot_decision_boundaries()

#testing predictions

X_train,T_train,labels_train, centres =generate_data(n_samples=100, n_features=2, n_classes=4, std=0.001, seed=1)

X_test ,T_test,labels_test, _ =generate_data(n_samples=100, n_features=2, n_classes=4, std=0.001, seed= 2,centres=centres)

softmax = Softmax(X=X_train, T= T_train)
softmax.fit()

pred_labels = softmax.predict(X_test) 
accuracy = softmax.calc_accuracy(pred_labels=pred_labels,true_labels=labels_test)
 
print(f"accuracy:{accuracy}")


softmax.plot_decision_boundaries() # This will only work if the number of features = 2