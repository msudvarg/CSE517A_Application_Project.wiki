Welcome to the CSE517A_Application_Project wiki!

# The Purpose

President Trump is well known in the public's eyes for being a prolific tweeter, with a distinctive style to his tweets. But how true is this statement? Compared to our previous president, President Obama, can we say that Trump's style really is distinctive? Given a list of tweets from both presidents (data from https://github.com/fivethirtyeight/data/tree/master/twitter-ratio), can we build a predictive model to classify a tweet written by Obama or Trump?

# Task 1: Dataset and Linear Classifier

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

# Option Task 2: Decision Trees

We use Matlab's fitctree to fit a classification tree to our data. Once again, we use 10-fold cross-validation as explained above. We train our classifier, then run the decision tree to classify our validation data. We find the average error measure (ratio of misclassified data to total data) after 10 runs.

The average error measure from 10-fold cross validation is 0.1106 (11.06%).