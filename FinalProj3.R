
##### LOAD THE PACKAGES
library(MASS)
library(class)
library(boot)
library(ROCR)
library(e1071)
library(hnp)



# 1. DATA QUALITY CHECKS

Grid <- read.csv("Data_for_UCI_named.csv")
str(Grid)                                                # Structure of the dataset
dim(Grid)                                                # 10000 rows, 14 columns
summary(Grid)                                            # Check the ranges match the UCI description
sum(is.na(Grid))                                         # Missing values (0)
sum(duplicated(Grid))                                    # Duplicate rows (0)
Grid$stabf <- factor(Grid$stabf, levels = c("stable", "unstable"))   # "unstable" = the positive class we want to detect
table(Grid$stabf)                                        # 3,620 stable, 6,380 unstable
table(Grid$stabf) / nrow(Grid)                           # 36.2% stable, 63.8% unstable

# Remove two columns:
#   stab (column 13): stabf is just whether stab is positive, so it gives away
#                     the answer 
#   p1 (column 5):    p1 = -(p2 + p3 + p4), so it adds no information and
#                     would cause perfect multicollinearity
Grid <- Grid[, -c(5, 13)]
dim(Grid)                                                # 10000 rows, 11 predictors + stabf
names(Grid)


# 2. EXPLORATORY DATA ANALYSIS (Figure 1)
# Which variables seem related to stability, and are the predictors related to
# each other?

draw_boxplots <- function() {
  par(mfrow = c(3, 4))
  for (v in names(Grid)[1:11]) {
    boxplot(Grid[, v] ~ Grid$stabf, main = v, xlab = "", ylab = v,
            col = c("lightblue", "salmon"))              # Each predictor split by stable / unstable
  }
  par(mfrow = c(1, 1))
}
draw_boxplots()                                          # Show in the Plots pane

# Save a large, readable copy of Figure 1 for the report
png("Figure1_boxplots.png", width = 1200, height = 900, res = 110)
draw_boxplots()
dev.off()

round(cor(Grid[, 1:11]), 2)                              # Correlations between predictors (all between -0.02 and 0.02)



# 3. TRAINING AND TEST SETS, SCALING AND BASELINE

set.seed(2)                                              # Fixed seed, so the split is the same every time
train = sample(1:nrow(Grid), nrow(Grid) / 2)             # Row numbers of the 5,000 training grids
Grid.test = Grid[-train, ]                               # The other 5,000 grids form the test set
stabf.test = Grid$stabf[-train]                          # Actual results for the test grids

# Scaling (Deep Learning Lab): model.matrix() makes the predictor matrix
# (-1 omits the intercept) and scale() standardises each column (mean 0, sd 1).
# Used by KNN, because KNN uses distances. Note: scaled using all observations
# (see Limitations in the report). svm() scales its inputs itself by default.
x <- scale(model.matrix(stabf ~ . - 1, data = Grid))
y <- Grid$stabf

# Deep Learning Lab: proportion of predictions that match the true class
accuracy <- function(pred, truth)
  mean(drop(pred) == drop(truth))

# Baseline: accuracy of always predicting the most common class ("unstable").
# Any model worth using has to beat this.
mean(stabf.test == "unstable")                           # 0.6412 (3,206 of 5,000 test grids are unstable)

# 4. LOGISTIC REGRESSION (GLM) (Table 1, Figure 2)

# 4.1 Main-effects model with all 11 predictors
glm.fits <- glm(stabf ~ ., data = Grid[train, ], family = binomial)   # "." means every other column
summary(glm.fits)                                        # tau and g significant; p2-p4 not
coef(glm.fits)                                           # Coefficients (log-odds scale)
exp(coef(glm.fits))                                      # Odds ratios (tau1: exp(0.3197) = 1.377)

# 4.2 Model with all 55 pairwise interactions (lets the boundary be non-linear)
glm.fits2 <- glm(stabf ~ .^2, data = Grid[train, ], family = binomial)

# 4.3 Backward selection with stepAIC, starting from the interaction model
# (takes a few minutes: it refits the model many times)
best_model <- stepAIC(glm.fits2, direction = "backward", trace = FALSE)   # trace = FALSE hides the step-by-step printout
summary(best_model)                                      # Keeps tau_i:g_i for all four participants
AIC(glm.fits, glm.fits2, best_model)                     # Table 1: AIC of the three models (lower is better)

# 4.4 10-fold cross-validation (CV and Bootstrap Lab)
# For a logistic regression, cv.glm() gives the average squared difference
# between the actual 0/1 outcome and the predicted probability (lower is better)
set.seed(17)
cv.error.10 <- rep(0, 3)
cv.error.10[1] <- cv.glm(Grid[train, ], glm.fits, K = 10)$delta[1]
cv.error.10[2] <- cv.glm(Grid[train, ], glm.fits2, K = 10)$delta[1]
cv.error.10[3] <- cv.glm(Grid[train, ], best_model, K = 10)$delta[1]
cv.error.10                                              # Table 1: CV loss for main effects, all interactions, stepAIC

# 4.5 Residual analysis (Figure 2)
set.seed(3)
hnp(glm.fits)                                            # Figure 2(a): main-effects model
hnp(best_model)                                          # Figure 2(b): stepAIC model

# 4.6 Classifying the test set: "unstable" if the probability is above 0.5
glm.probs <- predict(glm.fits, Grid.test, type = "response")   # Probabilities for the test grids
glm.pred <- rep("stable", nrow(Grid.test))               # Start with "stable" for everyone
glm.pred[glm.probs > .5] <- "unstable"                   # Change to "unstable" if the probability is above 0.5
table(glm.pred, stabf.test)                              # Confusion matrix: predicted vs actual
accuracy(glm.pred, stabf.test)                           # Main effects: 81.24%

glm.probs2 <- predict(glm.fits2, Grid.test, type = "response")
glm.pred2 <- rep("stable", nrow(Grid.test))
glm.pred2[glm.probs2 > .5] <- "unstable"
table(glm.pred2, stabf.test)
accuracy(glm.pred2, stabf.test)                          # All interactions: 87.92%

step.probs <- predict(best_model, Grid.test, type = "response")
step.pred <- rep("stable", nrow(Grid.test))
step.pred[step.probs > .5] <- "unstable"
table(step.pred, stabf.test)
accuracy(step.pred, stabf.test)                          # stepAIC: 87.94%

# Training accuracy, to check for overfitting (similar to the test accuracy,
# so the main-effects model is too simple rather than overfitting)
glm.probs.train <- predict(glm.fits, type = "response")  # No data given = training data
glm.pred.train <- rep("stable", length(train))
glm.pred.train[glm.probs.train > .5] <- "unstable"
accuracy(glm.pred.train, Grid$stabf[train])              # 81.84%

# 5. LINEAR AND QUADRATIC DISCRIMINANT ANALYSIS

# 5.1 LDA: shared covariance matrix, linear boundary
lda.fit <- lda(stabf ~ ., data = Grid, subset = train)   # Fitted on the training grids only
lda.fit                                                  # Prior probabilities, group means and coefficients
plot(lda.fit)                                            # Histograms of the discriminant score for each class
lda.pred <- predict(lda.fit, Grid.test)
lda.class <- lda.pred$class                              # Class with the highest discriminant score
table(lda.class, stabf.test)
accuracy(lda.class, stabf.test)                          # 81.20%

# 5.2 QDA: separate covariance matrix for each class, quadratic boundary
qda.fit <- qda(stabf ~ ., data = Grid, subset = train)
qda.fit
qda.class <- predict(qda.fit, Grid.test)$class
table(qda.class, stabf.test)
accuracy(qda.class, stabf.test)                          # 87.48%


# 6. K-NEAREST NEIGHBOURS (Figure 3)
# knn() uses Euclidean distances, so it uses the standardised matrix x

train.X <- x[train, ]                                    # Training predictors
test.X <- x[-train, ]                                    # Test predictors
train.Y <- y[train]                                      # Training classes
set.seed(1)
knn.pred <- knn(train.X, test.X, train.Y, k = 1)         # K = 1: very flexible (high variance)
table(knn.pred, stabf.test)
accuracy(knn.pred, stabf.test)                           # 80.68%
knn.pred <- knn(train.X, test.X, train.Y, k = 5)         # K = 5
accuracy(knn.pred, stabf.test)                           # 84.48%

# Choosing K without using the test set (validation set approach): about a
# third of the training grids are held back as a validation set, and the
# validation error is worked out for each K
val <- sample(c(TRUE, FALSE), nrow(train.X), replace = TRUE, prob = c(1/3, 2/3))   # TRUE = validation grid
k_values <- seq(1, 75, by = 2)                           # Odd values of K avoid tied votes
val.errors <- rep(NA, length(k_values))
for (i in 1:length(k_values)) {
  pred <- knn(train.X[!val, ], train.X[val, ], train.Y[!val], k = k_values[i])
  val.errors[i] <- mean(pred != train.Y[val])            # Validation error for this K
}
plot(k_values, val.errors, type = "b", xlab = "K", ylab = "Validation error")   # Figure 3
best_k <- k_values[which.min(val.errors)]
points(best_k, min(val.errors), col = "red", cex = 2, pch = 20)   # Marks the best K in red
best_k                                                   # 7

knn.pred <- knn(train.X, test.X, train.Y, k = best_k)    # KNN on the test set with the chosen K
table(knn.pred, stabf.test)
accuracy(knn.pred, stabf.test)                           # 85.28%


# 7. SUPPORT VECTOR MACHINE (Chapter 9 Lab) (Figure 4)

# Untuned radial SVM, for comparison
svmfit=svm(stabf~., data=Grid[train,], kernel="radial", gamma=1, cost=1)
summary(svmfit)

# 10-fold CV over cost (C) and gamma (takes around 10-20 minutes)
set.seed(1)
tune.out=tune(svm, stabf~., data=Grid[train,], kernel="radial", ranges=list(cost=c(0.1,1,10,100),gamma=c(0.01,0.1,0.5,1)))
summary(tune.out)                                        # Best: cost = 10, gamma = 0.1, CV error 4.70%
bestmod=tune.out$best.model
summary(bestmod)                                         # 906 support vectors
svm.pred=predict(bestmod,newdata=Grid.test)
table(true=stabf.test, pred=svm.pred)
accuracy(svm.pred,stabf.test)                            # 95.50%

# ROC curves (Chapter 9 Lab) (Figure 4)
# Black = tuned SVM, red = very flexible SVM (gamma = 50) to show overfitting
rocplot=function(pred, truth, ...){
  predob = prediction(pred, truth)
  perf = performance(predob, "tpr", "fpr")
  plot(perf,...)}
svmfit.opt=svm(stabf~., data=Grid[train,], kernel="radial",gamma=tune.out$best.parameters$gamma, cost=tune.out$best.parameters$cost,decision.values=T)
fitted=attributes(predict(svmfit.opt,Grid[train,],decision.values=TRUE))$decision.values
par(mfrow=c(1,2))
rocplot(fitted,Grid[train,"stabf"],main="Training Data")
svmfit.flex=svm(stabf~., data=Grid[train,], kernel="radial",gamma=50, cost=1, decision.values=T)
fitted=attributes(predict(svmfit.flex,Grid[train,],decision.values=T))$decision.values
rocplot(fitted,Grid[train,"stabf"],add=T,col="red")
fitted=attributes(predict(svmfit.opt,Grid[-train,],decision.values=T))$decision.values
rocplot(fitted,Grid[-train,"stabf"],main="Test Data")
fitted=attributes(predict(svmfit.flex,Grid[-train,],decision.values=T))$decision.values
rocplot(fitted,Grid[-train,"stabf"],add=T,col="red")
par(mfrow=c(1,1))


# 8. COMPARING THE METHODS (Table 2)

##### 8.1 Test accuracy of every method (Table 2)
mean(stabf.test == "unstable")                           # Baseline: always predicting unstable (64.12%)
accuracy(glm.pred, stabf.test)                           # Main-effects logistic regression (81.24%)
accuracy(glm.pred2, stabf.test)                          # Logistic regression with all interactions (87.92%)
accuracy(step.pred, stabf.test)                          # Logistic regression, stepAIC (87.94%)
accuracy(lda.class, stabf.test)                          # LDA (81.20%)
accuracy(qda.class, stabf.test)                          # QDA (87.48%)
accuracy(knn.pred, stabf.test)                           # KNN with K = 7 (85.28%)
accuracy(svm.pred, stabf.test)                           # Radial SVM (95.50%)

##### 8.2 Types of error
# False positive rate (FPR): stable grids predicted to be unstable (false alarm)
# False negative rate (FNR): unstable grids predicted to be stable (missed)
# For a grid operator, a missed unstable grid is the more dangerous mistake.

# Main-effects logistic regression
aa = table(glm.pred, stabf.test)                         # Rows = predicted, columns = actual
aa
aa[2,1]/sum(aa[,1])                                      # FPR: 533 / 1,794 = 29.71%
aa[1,2]/sum(aa[,2])                                      # FNR: 405 / 3,206 = 12.63%

# Radial SVM
aa = table(svm.pred, stabf.test)
aa
aa[2,1]/sum(aa[,1])                                      # FPR: 104 / 1,794 = 5.80%
aa[1,2]/sum(aa[,2])                                      # FNR: 121 / 3,206 = 3.77%

