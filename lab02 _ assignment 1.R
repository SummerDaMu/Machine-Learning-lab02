library(tidyverse)
library(caret)
library(glmnet)
#----------------------------------------------1. Report the underlying probabilistic model-----------------------------
#read csv, divide into training data and test data 
O_tec <- read_delim('tecator.csv', ",")  # 215 obs, 104 variables
n <- ncol(O_tec)
tec <- data.frame(O_tec[,c(n-2, 2:(n-3))]) #fat & channels
set.seed(12345)
n = nrow(tec) 
id = sample(1:n, floor(n*0.5))
train = tec[id,]  # 107 obs
test = tec[-id,]  # 108 obs
#scale
scaler = preProcess(train)
train_s = predict(scaler, train)
test_s = predict(scaler, test)
#1. build a linear regression model, with fat is y, channels are x.
tm_lr <- lm(Fat ~ ., data = train_s)
#2. estimate the training and test errors.
# Created MSE function 
a2_mse <- function(y, y_hat) mean((y - y_hat)^2)
pred_train <- as.vector(predict(tm_lr, newdata = train_s))
train_MSE <- a2_mse(train_s$Fat, pred_train)
print(train_MSE) # 3.599145e-05
pred_test <- as.vector(predict(tm_lr, newdata = test_s))
test_MSE <- a2_mse(test_s$Fat, pred_test)
print(test_MSE) # 4.554344
#3.comment
#The training MSE is approximately 0.000036, which is very close to zero. However, the test MSE is considerably higher at 4.554344. This large difference suggests that the linear regression model suffers from overfitting. Although it fits the training data very well, its predictive performance on unseen test data is poor. This may be due to the large number of predictors relative to the number of training observations.

#----------------------------------------------2. lasso regression formulator---------------------------------------

#----------------------------------------------3. fit lasso model to train----------------------------------------------
#1. model to training data
tm_lasso <- glmnet(as.matrix(train_s[,2:101]), 
                   train_s$Fat, 
                   alpha = 1, 
                   family = "gaussian")
#2. plot, regression coefficients, log lambda, interpret.
tm_lasso_plot <- function(){
  plot(tm_lasso, xvar = "lambda", label = TRUE, sign.lambda =0)
}
tm_lasso_plot()
#3. lambda with three penalty factors
pf_lasso <- tm_lasso$lambda[tm_lasso$df == 3] #find all lambdas (penalty factors) with three features.
pf_lasso_range <- range(pf_lasso) #find the largest and smallest one.
print(pf_lasso_range) #0.05623144 0.06773096
#The penalty factor (lambda) should be chosen between approximately 0.0561 and 0.0679, since this range corresponds to models with exactly three non-zero coefficients. For example, a lambda value within this range can be selected to obtain a model with three features.
#----------------------------------------------4, ridge model-----------------------------------------------------------
#1. model to training data
tm_ridge <- glmnet(as.matrix(train_s[,2:101]), 
                   train_s$Fat, 
                   alpha = 0, 
                   family = "gaussian")
#2. plot, regression coefficients, log lambda, interpret.
tm_ridge_plot <- function(){
  plot(tm_ridge, xvar = "lambda", label = TRUE, sign.lambda =0)
}
tm_ridge_plot()
#3. what value of penalty factor
pf_ridge <- tm_ridge$lambda[tm_ridge$df == 3] 
print(pf_ridge) # 0, because all df equal to 100
#The main difference between LASSO and Ridge regression is their variable selection ability. LASSO (alpha = 1) can shrink some coefficients exactly to zero, allowing it to select a subset of features. In our case, LASSO can select a model with only three non-zero coefficients.
#In contrast, Ridge regression (alpha = 0) shrinks the coefficients towards zero but generally does not set them exactly to zero. This explains why the Ridge model retains all 100 features for the tested lambda values.
#Therefore, LASSO is more suitable when the objective is to select a model with only three features, whereas Ridge is more suitable when we want to retain all predictors while reducing the magnitude of their coefficients.

#----------------------------------------------5.cross-validation---------------------------------------
tm_cv_lasso <- cv.glmnet(as.matrix(train_s[,2:101]),
                         train_s$Fat,
                         alpha = 1,
                         family = 'gaussian')
plot(tm_cv_lasso, sign.lambda = 1)

#comment 
#As log(λ) increases, the mean squared error (MSE) also increases. This indicates that stronger regularisation leads to higher prediction errors. A larger λ shrinks more regression coefficients towards zero, which may cause the model to underfit the data. Therefore, a smaller λ provides better predictive performance within the range shown in the plot.
lasso_coef <- coef(tm_cv_lasso, s='lambda.min') #optimal lambda and variables
sum(lasso_coef[-1] != 0) # there are 8 variables were chosen in this model.
print(tm_cv_lasso$lambda.min) #the smallest lambda is 0.004561105

#does optimal λ value results in a better prediction than log λ = −4.
# CV score at optimal lambda
min_cv <- min(tm_cv_lasso$cvm)
print(min_cv) # the smallest mse 0.08361769
# Find lambda closest to log(lambda) = -4
idx_4 <- which.min(abs(log(tm_cv_lasso$lambda) - (-4)))
# CV score at log(lambda) = -4
cv_4 <- tm_cv_lasso$cvm[idx_4]
print(cv_4) #0.1583491
# Mark optimal lambda
abline(v = log(tm_cv_lasso$lambda.min),
       col = "red", lty = 2, lwd = 2)
# Mark log(lambda) = -4
abline(v = -4,
       col = "blue", lty = 2, lwd = 2)
legend("topright",
       legend = c("Optimal lambda", "log(lambda) = -4"),
       col = c("red", "blue"),
       lty = 2)
#comment
#The optimal lambda (log(λ) ≈ -5.39) produces a lower cross-validation MSE (0.08362) compared with log(λ) = -4 (MSE = 0.15835). Furthermore, the error bars at these two values do not overlap, suggesting that the optimal lambda provides a substantially better predictive performance. This provides evidence of a potentially statistically significant improvement, although a formal statistical test would be required to confirm significance.
#scatter plot
# Predict test values using optimal lambda
pred_test_lasso <- predict(
  tm_cv_lasso,
  newx = as.matrix(test_s[, 2:101]),
  s = "lambda.min"
)
plot(
  test_s$Fat,
  as.vector(pred_test_lasso),
  xlab = "Original test values",
  ylab = "Predicted test values",
  main = "Original vs Predicted Test Values",
  pch = 19,
  col = rgb(0, 0, 1, 0.5),
  cex = 1.2
)
# Add a reference line
abline(0, 1, col = "red", lwd = 2)
lasso_test_MSE <- a2_mse(
  test_s$Fat,
  as.vector(pred_test_lasso)
)
print(lasso_test_MSE) #0.08619986
#comment
#The scatter plot compares the original test values with the predicted test values obtained using the optimal lambda. The red diagonal line represents perfect predictions. The LASSO model achieved a test MSE of 0.0862, which is substantially lower than the test MSE of 4.5543 obtained from ordinary linear regression. This suggests that LASSO provides better predictive performance on the test dataset.
