# The Purpose

President Trump is well known in the public's eyes for being a prolific tweeter, with a distinctive style to his tweets. But how true is this statement? Compared to our previous president, President Obama, can we say that Trump's style really is distinctive? Given a list of tweets from both presidents (data from https://github.com/fivethirtyeight/data/tree/master/twitter-ratio), can we build a predictive model to classify a tweet written by Obama or Trump?

# Milestone 1: Dataset and Linear Classifier

## Data

Lists of tweets from both presidents are available as CSV files from FiveThirtyEight's github repository above. In total, we analyze 3207 of Barack Obama's tweets from August 2014 through October 2017. We have 3232 of Donald Trump's tweets from August 2016 through October 2017.

Using Matlab's Text Analytics Toolbox, we perform the following actions to vectorize each tweet:

* Convert all characters to lowercase
* Perform regular expression replacement to remove links at the end of each tweet
* Tokenize
* Normalize using the Porter Stemmer algorithm
* Create a bag of words
* Remove words appearing 2 or fewer times
* Remove empty vectors from our dataset

This results in a 2937x6439 sparse matrix, a data set of 2937 dimensions and 6439 points.

We then shuffle our data, which is necessary since our data is initially ordered with Obama's tweets first, then Trump's tweets, all in reverse chronological order. We use a fixed random stream to permute the data, keeping this permutation the same across all tests.

## Linear Classifier

We use ridge regression with a lambda value of 0.1 to train a linear classifier on our dataset. We run gradient descent, terminating after our gradient is less than 10<sup>-6</sup>. We perform 10-fold cross-validation, finding the mean area under the ROC curve across all runs.

Our average AUC measure from 10-fold cross-validation is 0.9680 (96.80%).

We then experiment with two additional data preprocessing methods, comparing the results to our initial performance.

First, after tokenizing our data, we remove stop words. We perform 10-fold cross validation again (using the same training and validation splits as we did previously). This time, our average AUC measure is 0.9675 (96.75%), which is slightly worse performance, although the difference is very minor. In text classification, removal of stop words is usually beneficial. However, for our classification problem, it makes sense to keep stop words, since their use can help characterize the different tweeting styles between the two presidents.

Next, we consider the performance difference from erasing punctuation from the text before converting letters to lowercase. We again perform 10-fold cross validation, this time getting an average AUC of 0.9604 (96.04%), which is even worse performance. Again, while this preprocessing step is usually helpful, for our experiment considering punctuation does improve performance slightly, as both presidents have different writing styles, of which punctuation plays a part. For example, in our data, only 1% of Obama's tweets contained ellipses (...), but almost 8% of Trump's did.

# Optional Task: Decision Trees

We use Matlab's fitctree to fit a classification tree to our data. Once again, we use 10-fold cross-validation as explained above. We train our classifier, then run the decision tree to classify our validation data. We find the average error measure (ratio of misclassified data to total data) after 10 runs.

The average error measure from 10-fold cross validation is 0.0638 (6.38%).

We experiment with the two additional preprocessing steps described above for our linear classifier. When removing stop words, our average error measure is 0.0698 (6.98%), which again demonstrates worse performance.

When removing punctuation, our average error is 0.1156 (11.56%), which is significantly worse performance. This is even more significant than the performance loss in training our linear classifier after removing punctuation.

Given these results, for all following experiments on our data, we will proceed without removing stop words or punctuation.

# Milestone 2: Gaussian Processes

We attempt to use Gaussian Processes to classify our text data. We use the free GPML Toolbox for Matlab: http://www.gaussianprocess.org/gpml/code/matlab/doc/ 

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

## Problem Analysis

Classification with Gaussian Processes is not effective for our problem. This issue is rooted in two problems, one practical and one theoretical. For practical purposes, our data lends itself to computation issues with unfeasible runtimes. The curse of dimensionality also makes this a poor approach in theory.

### Computational Issues

Due to the size of our data set, it was not feasible to tune the hyperparameters on every validation using the entire training data. Consequently, we followed the instructions from Rasmussen to just take a random sample of of the training set at each validation split and optimize the hyperparameters on that subset. Seemingly the hyperparameter remained relatively stable, so this seemed to work.  

However, even using this approach, a complication arose in optimizing the hyperparameters. The covariance matrix became singular because the optimizer used very large length scales on account of the high dimensionality of our data. To make the optimization converge, we had to set priors for the hyperparameters. 

### Curse of Dimensionality

With approximately 6000 variables, our dataset is very wide. Thus, all of the individual data points are very far away from one another. Consequently for predictions the values tended to be very close, if not uniformly zero. This  led to degradation of performance. 

We tried using the PCA trick by applying PCA to the debt and working in a lower dimensional space. However, we were not able to improve performance.

We also attempted to use the logistic likelihood function, leveraging expectation propagation to compute predictions. This became computationally unfeasible, requiring too much time to complete, so no results were had from this approach. Given the nature of the data, we find it unlikely, even given more computing power and time, that we could train an effective classifier in this way.

# Milestone 3: Principal Component Analysis

Principal Component Analysis (PCA) allows us to perform dimensionality reduction on our data, using an orthogonal transformation to convert the data to a lower dimensional space along the directions of greatest variance. This allows for faster runtime performance without having to sacrifice significant accuracy.

## Finding PCA Parameters

We use Matlab to extract the principal components from our data set. Plotting principal component eigenvalues (which correspond to variance along each direction), we see the following:

![](https://github.com/msudvarg/CSE517A_Application_Project/blob/master/figures/pca_eigenvalues.jpg)

So we see, even though our data has high dimensionality (2937), we can rotate our data so that it varies significantly on a much smaller subset of these dimensions. The first principal component has a corresponding eigenvector of 14.9, and only the first 40 have variances greater than 10% of the first one.

Unfortunately, the first handful of principal components do not account for much variance in our data. Plotting cumulative variance accounted for by each principal component, we see the following:

![](https://github.com/msudvarg/CSE517A_Application_Project/blob/master/figures/pca_cum_variance.jpg)

Since our data is so sparse, unfortunately PCA does not perform drastic dimensionality reduction on our data. In many applications, one will see a sharp decline in eigenvector values after the first few principal components, corresponding to a sharp increase in cumulative variance. Given the sparsity of our text data, The first 1440 principal components correspond to 90% of the variance in our data. 

In an attempt to make our data less sparse, we reprocess our text data, removing infrequent words. We retrain our linear classifier, and run PCA on our data, for different word frequency thresholds. For each frequency threshold, we also perform PCA 10 times, determining the mean runtime on our system. Results follow:

| Frequency | Dimensionality | VAR > 10% MAX | % Reduction | 90% VAR | % Reduction | AUC   | PCA Runtime (s) |
|-----------|----------------|---------------|-------------|---------|-------------|-------| ----------------|
| 2         | 2937           | 40            | 98.6        | 1440    | 51.0        | 0.968 | 27.7 |
| 4         | 2078           | 47            | 97.7        | 1156    | 44.4        | 0.987 | 10.2 |
| 6         | 1667           | 51            | 96.9        | 988     | 40.7        | 0.991 | 6.2 |
| 8         | 1409           | 55            | 96.1        | 869     | 38.3        | 0.992 | 4.3 |
| 10        | 1225           | 59            | 95.2        | 777     | 36.6        | 0.993 | 3.3 |
| 12        | 1094           | 61            | 94.4        | 708     | 35.3        | 0.993 | 2.7 |
| 14        | 986            | 66            | 93.3        | 649     | 34.2        | 0.993 | 2.2 |
| 16        | 888            | 69            | 92.2        | 594     | 33.1        | 0.993 | 1.9 |
| 18        | 823            | 70            | 91.5        | 557     | 32.3        | 0.993 | 1.6 |
| 20        | 773            | 73            | 90.6        | 527     | 31.8        | 0.993 | 1.5 |

How can we interpret these results? We see that as we remove words appearing with greater frequency (the first column), the dimensionality of our data decreases (second column). As the dimensionality decreases, the number of principal eigenvalues with values greater than 10% of the first eigenvalue (third column) increases. If we use this as our criteria for principal component selection, our dimensionality reduction (fourth column) gets worse as we remove more infrequent words. We do see the number of eigenvalues accounting for 90% of the total variance (fifth column) decreasing with dimensionality; however, this value does not decrease as quickly as the dimensionality. If we use this as our criteria for principal component selection, our dimensionality reduction (sixth column) again gets worse.

These results are surprising. As we remove more of the infrequent words from our data, we expect our data to become less sparse, which should in turn allow for more effective dimensionality reduction through PCA. However, what we are really doing is initial dimensionality reduction through preprocessing. Since we are already reducing the dimensionality of our data, removing information in this way causes additional improvements in dimensionality reduction through PCA get worse.

Finally, in the seventh column, we see the area under the ROC curve for our linear classifier increases as our dimensionality decreases, until it remains the same (to three significant figures) after removing words appearing 10 or fewer times.

PCA runtime (eighth column) is important to consider as well. Later, when we analyze PCA performance, we will look at how much runtime improvement we gain compared to reduction in accuracy. We expect to be able to train our classification models more quickly after reducing dimensionality. However, performing the dimensionality reduction itself takes time, which must be taken into consideration. In theory, PCA should be performed in O(d<sup>2</sup>n+d<sup>3</sup>) time. We plot the actual runtimes for each frequency threshold against dimension, comparing to the theoretical runtime (d<sup>2</sup>n+d<sup>3</sup>)\*3\*10<sup>-3</sup>. We see that the actual runtime closely scales with the theoretical values:

![](https://github.com/msudvarg/CSE517A_Application_Project/blob/master/figures/pca_runtime.jpg)

Since PCA seems to have the most drastic performance with a frequency threshold of 2,  and our linear model stops performing better after a frequency threshold of 10, we will further examine the results of PCA with both of these preprocessing methods.

We've already seen the plots of principal component eigenvalues and cumulative variance for preprocessing with removal of words appearing 2 or fewer times. As a comparison, we visualize the same plots for removal of words appearing 10 or fewer times:

![](https://github.com/msudvarg/CSE517A_Application_Project/blob/master/figures/pca_eigenvalues_10.jpg)
![](https://github.com/msudvarg/CSE517A_Application_Project/blob/master/figures/pca_cum_variance_10.jpg)

## Performance and Results

We measure the runtime and classification performance PCA gives us, comparing our original results with those obtained from removing words appearing 10 or fewer times. We use different numbers of principal components to obtain results, starting with those that account for 90% of total variance, then those that account for at least 10% of the variance of the first principal component. Results are as follows:

| Infrequent Word Threshold | Principal Components | Linear Time (s) | Time With PCA (s) | Linear AUC | DT Time (s) |  Time With PCA (s) | DT Error | 
|---------------------------|----------------------|-----------------|-------------------|------------|-------------|--------------------|----------| 
| 2                         | Original Data        | 26.6            | 26.6              | 0.968      | 33.7        | 0.0638             | 0.0638   | 
| 2                         | 1440                 | 63.3            | 91.0              | 0.993      | 37.6        | 27.8033            | 0.1033   | 
| 2                         | 40                   | 1.7             | 29.4              | 0.986      | 0.8         | 27.7871            | 0.0871   | 
| 10                        | Original Data        | 25.6            | 25.6              | 0.993      | 14.7        | 0.0641             | 0.0641   | 
| 10                        | 777                  | 31.9            | 35.2              | 0.994      | 16.8        | 3.3992             | 0.0992   | 
| 10                        | 59                   | 2.5             | 5.8               | 0.989      | 1.1         | 3.3893             | 0.0893   | 

These results are interesting. First, we see that runtime increases when training a linear classifier (third column) using the principal components accounting for 90% of total variance. This is also true when training a decision tree (sixth column), although the increase in runtime is most drastic for training a linear model after removing words appearing 2 or fewer times. So, even though we've performed dimensionality reduction, since we are still using so many features in a transformed space, runtime performance gets worse. Our runtime performance does, however, get significantly better when using far fewer principal components.

We also find surprising results in classification performance. As one would expect, decision tree error (eighth column) gets worse with the initial dimensionality reduction to principal components accounting for 90% of total variance. However, it gets better (though not as good as with the original data set) when we reduce further. This may be because of the decision tree's propensity to overfit, given the complexity that can come with such high dimensional data.

The area under the ROC curve for the linear classifier (fifth column) increases compared to both sets of original data when using the principal components accounting for 90% of the variance. It seems that our runtime increase pays off, corresponding to a slightly more powerful model. However, given the very slight increase in the AUC, this may not be a worthwhile approach. The slight decrease in classification performance when only using the principal components accounting for at least 10% of the variance of the first one, compared to the drastic improvement in runtime, makes this a worthy approach. In fact, for our first data set (removing words appearing 2 or fewer times), the AUC is still better than for the original dataset, and runtime is over 15 times faster. This makes for very promising results.

One must also consider the time it takes to perform PCA itself. Adding this time to the time it takes to train our linear model (fourth column), we see that total runtime is slightly worse when removing words appearing 2 or fewer times, even when using only 40 principal components. However, when we remove words appearing 10 or fewer times, PCA speeds up substantially. The PCA runtime is still longer than the time it takes to train the linear model, but the total time is still much faster than when we do not perform PCA. This makes PCA a very effective approach, given this level of preprocessing.

Since training a decision tree in Matlab is so fast, when we add the time it takes to perform PCA (seventh column), our total runtime increases dramatically. So we see even less reason to use PCA before training a decision tree on our data.

One must note, however, that it is not quite fair to add PCA runtime to the training time. For each preprocessed data set, we must only perform PCA once. From there, we can train any number of models. So this analysis does not tell us, even in the case of removing words appearing 2 or fewer times, that PCA is necessarily worthless from a runtime perspective.

# Milestone 4: Final Comparison

Now we take everything we've done (linear classifier, decision tree, Gaussian Processes, PCA) and perform 10 reruns of 10-fold cross validation to compare our methods. For each run, we define a new random ordering of data for our cross validation, keeping the ordering the same across all machine learning methods for that run. Since we've already found preprocessing with removal of words appearing 10 or fewer times to be an efficient and effective approach, we will use this as our elimination threshold here.

For our linear classifier, we once again train using ridge regression, initializing weights to 0. For each run, we measure the mean area under the ROC curve and the total time to run 10-fold cross validation.

For the decision tree, we train with Matlab's fitted classification tree, for each run measuring the mean classification error and the total time to run 10-fold cross validation.

We then perform PCA on our data, measuring the time to perform PCA for each run. With our preprocessing, our data is highly dimensional, with 1225 features. Using principal components with eigenvalues greater than 10% of the first principal component, we end up with 56 features, which significantly reduces dimensionality. We again measure AUC and runtime of the linear model, as well as classification error and runtime for the decision tree, this time training on our transformed dataset.

Results for this experiment are summarized as follows:

| Run     | Linear AUC | Linear Time (s) | DT Error | DT Time (s) | PCA Time (s) | PCA Linear AUC | PCA Linear Time (s) | PCA DT Error | PCA DT Time (s) | 
|---------|------------|-----------------|----------|-------------|--------------|----------------|---------------------|--------------|-----------------| 
| 1       | 0.993      | 25.1            | 0.064    | 16.8        | 3.33         | 0.989          | 2.51                | 0.089        | 1.14            | 
| 2       | 0.992      | 27.0            | 0.067    | 17.0        | 3.33         | 0.989          | 2.49                | 0.092        | 1.07            | 
| 3       | 0.992      | 25.9            | 0.065    | 16.7        | 3.34         | 0.989          | 2.51                | 0.088        | 1.09            | 
| 4       | 0.992      | 25.3            | 0.069    | 15.6        | 3.24         | 0.989          | 2.49                | 0.093        | 1.09            | 
| 5       | 0.992      | 27.8            | 0.067    | 15.0        | 3.44         | 0.989          | 2.62                | 0.090        | 1.08            | 
| 6       | 0.992      | 26.7            | 0.067    | 16.0        | 3.37         | 0.989          | 2.52                | 0.088        | 1.10            | 
| 7       | 0.992      | 24.7            | 0.067    | 15.4        | 3.35         | 0.989          | 2.51                | 0.088        | 1.07            | 
| 8       | 0.992      | 25.2            | 0.064    | 15.8        | 3.31         | 0.989          | 2.51                | 0.087        | 1.09            | 
| 9       | 0.992      | 24.3            | 0.069    | 15.1        | 3.33         | 0.989          | 2.48                | 0.090        | 1.08            | 
| 10      | 0.992      | 27.7            | 0.069    | 15.5        | 3.32         | 0.989          | 2.51                | 0.093        | 1.09            | 
| Mean    | 0.992      | 26.0            | 0.067    | 15.9        | 3.34         | 0.989          | 2.51                | 0.090        | 1.09            | 
| Std Dev | 1.99E-04   | 1.2             | 0.002    | 0.7         | 0.05         | 9.62E-05       | 0.04                | 0.002        | 0.02            | 

The last rows describe the mean and standard deviation for each value across all runs.

## PCA

Given these results, we can perform a Student's paired T-Test with a two-tailed distribution to compare classification and runtime results from our linear model and decision tree before and after PCA was performed. We determine the probability that there is no performance different between the sets of results. Results follow:

* Linear AUC: 1.13E-12
* Linear Runtime: 4.46E-13
* DT Error: 9.57E-12
* DT Runtime: 2.19E-13

Clearly, given these extremely low probabilities, the difference in results before and after PCA is applied are statistically significant.

We also determine if there is a significant improvement in runtime if we also consider the time it takes to perform PCA. We perform the same T-Test to compare runtime results before PCA was performed and total runtime with PCA and training. Results follow:

* Linear Runtime: 1.52E-12
* DT Runtime: 2.52E-12

So we see that when we take into consideration the additional runtime necessary to perform PCA, the probabilities that the runtimes are the same increase by an order of magnitude for both models. However, these are still so low, that the difference in results is clearly statistically significant.

## Individual Models

Now we consider the statistical significance of each individual model.

For our linear model, we want to consider P(AUC > 0.5), since an AUC of 0.5 means that our classification model is no better than a random guess. Given a mean of 0.992 and standard deviation of 1.99E-4, our null hypothesis value 0.5 has a Z-score of -2477, essentially making P(AUC > 0.5) = 1. For our linear model with PCA, given a mean of 0.989 and standard deviation of 9.62E-5, our null hypothesis value 0.5 has a Z-score of -5080, again making P(AUC > 0.5) = 1. In both cases, our linear model provides statistically significant results.

For our decision tree, we want to consider P(Error < 0.5), since an error of 0.5 means that our decision tree classifies tweets at random. Given a mean of 0.067 and standard deviation of 0.0019, our null hypothesis value 0.5 has a Z-score of 233.71, essentially making P(Error < 0.5) = 1. For our decision tree with PCA, given a mean of 0.090 and a standard deviation of 0.0021, our null hypothesis value 0.5 has a Z-score of 196, again making P(Error < 0.5) = 1. In both cases, our linear model provides statistically significant results.

For our Gaussian Process model, we run with the same 10-fold cross validation splits using an RBF kernel. To improve runtime performance, as before, we first perform dimensionality reduction with PCA, using the first 5 principal components. Total runtime is 2032 seconds (almost 34 minutes). After optimizing hyperparameters, we have a length scale of 1.61 for our RBF kernel. This results in a mean classification accuracy of 0.479 and a standard deviation of 0.0248. This is actually worse than random selection. We would like to see classification accuracy greater than 0.5, so we use a null hypothesis P(Acc < 0.5). With a Z score of 0.856, P(Acc < 0.5) = 0.804. So while our results show a mean classification accuracy less than 0.5, we can only say with about 80% confidence that our classifier is worse than random selection.

We perform the same Gaussian Process training procedure, this time without first performing PCA. Total runtime is 5497 seconds (over 1.5 hours). This time, our mean classification accuracy is 0.464 with a standard deviation of 0.0329. This is even worse classification performance, but with a larger standard deviation, than when we performed Gaussian Processes on reduced features. Using the null hypothesis P(Acc < 0.5), we get a Z score of 1.11. So P(Acc < 0.5) = 0.866. So now we can say with about 87% confidence that our classifier is worse than random selection, which is stronger than our previous result, but does not exceed a 95% confidence.

## Conclusion

Our linear model classifies Tweets with the most predictive certainty. However, given the substantial runtime performance improvements, first applying dimensionality reduction in the form of PCA, then training a linear classifier with ridge regression, is probably the best approach for our dataset. Decision trees are also good classifiers, and run very quickly, especially after PCA is performed. Gaussian Process models do not perform well on our sparse, highly dimensional text data, and are thus not a good choice.