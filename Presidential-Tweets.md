# The Purpose

President Trump is well known in the public's eyes for being a prolific tweeter, with a distinctive style to his tweets. But how true is this statement? Compared to our previous president, President Obama, can we say that Trump's style really is distinctive? Given a list of tweets from both presidents (data from https://github.com/fivethirtyeight/data/tree/master/twitter-ratio), can we build a predictive model to classify a tweet written by Obama or Trump?

# Milestone 1: Dataset and Linear Classifier

## Data

Lists of tweets from both presidents are available as CSV files from FiveThirtyEight's github repository above. Using Matlab's Text Analytics Toolbox, we perform the following actions to vectorize each tweet:

* Erase punctuation
* Convert all characters to lowercase
* Perform regular expression replacement to remove links at the end of each tweet
* Tokenize
* Normalize using the Porter Stemmer algorithm
* Create a bag of words
* Remove words appearing 2 or fewer times
* Remove empty vectors from our dataset

## Linear Classifier

We then use ridge regression with a lambda value of 0.1 to train a linear classifier on our dataset. We perform 10-fold cross-validation as follows: We shuffle our data, taking the first 90% of data points as a training set and holding out the remaining 10% as a validation set. We train our classifier, then find the area under the curve (AUC) for our classifier as performed on the validation set. This method is done 10 times, and an average for the AUC is found.

Our average AUC measure from 10-fold cross-validation is 0.9572 (95.72%).

# Optional Task: Decision Trees

We use Matlab's fitctree to fit a classification tree to our data. Once again, we use 10-fold cross-validation as explained above. We train our classifier, then run the decision tree to classify our validation data. We find the average error measure (ratio of misclassified data to total data) after 10 runs.

The average error measure from 10-fold cross validation is 0.1106 (11.06%).

# Milestone 2: Gaussian Processes

We attempt to use Gaussian Processes to classify our text data.

## Kernels and Numerical Results

We ran Gaussian Process classification with three different kernels:

RBF kernel
* length scale = 1.61
* sigma = 0.8658
* noise = 0.5
* NLPD: 1.4250
* Accuracy: 0.5

Matern kernel 1
* df = 1.5
* hyperparameters (5,.11,.5)
* NLPD: 2.226
* Accuracy: 0.5

Matern kernel 2
* 0.5 df
* hyperparameters (.5,.86,.5)
* NLPD: 1.4250
* Accuracy: 0.5

As evidenced by our results, accuracy of the Gaussian Process classifiers was no better than random selection by a coin flip. 

Problems encountered: 

1) Computational issues. Due to the size of our data set, it was not feasible to tune the hyper parameters on every validation using the entire training data. Consequently, i followed the instructions from Rasmussen to just take a random sample of of the training set at each validation split and optimize the hyper parameters on that subset.  Seemingly the hyper parameter remained relatively stable, so this seemed to work.  

However, a complication in optimizing the hyper parameters was the covariance matrix would become  singular because the optimizer kept wanted very large length scales on account of the dimension of our data being so large ( more on this later). To make the optimization converge, i had to set priors for the hyper parameters. 

2) Curse of dimensionality 
Because our data set is so wide (~6000 variables),  all of the individual data points are very far away from one another. consequently for predictions the values tended to be very close, if not uniformly zero. This  led to degradation of performance. 

I tried using the PCA trick by applying PCA to the debt and working in a lower dimensional space. However, I was not able to improve performance 

Additionally, i also tried changed the likelihood to logistic, and using Expectation propagation to compute predictions. However, this was computationally unfeasible and i gave up 