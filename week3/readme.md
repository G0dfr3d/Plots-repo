In this week, in my classes the input data is going to be modified immediatlely and is going to get called X instead of X_mod

Flaw of using a single layer for softmax is that the decision boundaries are not curves so it is limited. Even for just binary classification, using more than one layer allows curved decision boundaries.

looks like accuracy decreases as we increase the number of classes , makes sense

for regularisation constant, with low standard deviation the accuracy is very high nd then drop immediately after a certain amount, make sense because low standard deviation means our tested data is more similar to trained data, for larger dtandard eviations the accuracy drops more slowly with a a decreasing gradent and seems to settle afterwards

For the perceptron accuracy grows very slowly as we increase the number of samples, so in applications we know we dont need that many number of sample to train data.

(i should have tested how the number of features affects the number accuracy, i should have also checked the convergeance rate for differnt number of feautres and classes for the loss function, what do you think, any other suggestions in this document add a hypotheses for all the tests and then explain teh results. )

please note that in this week's code the targets are in matrix form and not labels, from next week onwards the targets will be in label form.
