#Polynomial Regression- polyregression.py
import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
#--------------------------------------------------------------------------------------------------------------
def RMSE(actual,predicted):
  return (np.sqrt(np.mean((actual-predicted)**2)))
#--------------------------------------------------------------
salarydataset= pd.read_csv("Position_Salaries.csv")
#-------------Extract the Level and Salary Columns of the dataset--------------------------
x=salarydataset['Level']
y=salarydataset['Salary']
#-------------Split the data set into trainig and testing data set. 70% is for training and 30% is for testing--------------
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.3)
train_data = pd.concat([x_train , y_train], axis = 1)
test_data = pd.concat([x_train , y_train], axis = 1)
train_data.head()
pr = PolynomialFeatures(degree = 18)
x_poly=pr.fit_transform(pd.DataFrame(x))
#x_polytrain = pr.fit_transform(pd.DataFrame(x_train))
poly_regression = linear_model.LinearRegression()
#poly_regression.fit(x_polytrain, y_train)
poly_regression.fit(x_poly, y)
#----------------------- Use if we want to split the data set into testting set and training set---------------
#x_polytest=pr.fit_transform(pd.DataFrame(x_test))
#y_polytest=poly_regression.predict(x_polytest)
#y_polytrain=poly_regression.predict(x_polytrain)
y_poly=poly_regression.predict(x_poly)
plt.scatter(x,y,color="blue")
plt.plot(x,y_poly,color="red")
plt.show()
residuals = (y_poly- y)
rsquarevalue = r2_score(y,y_poly)
rmserror=RMSE(y,y_poly)
print("R^2 Score=",rsquarevalue)
print("RMSE =",rmserror)
#--------------------------------- Thank You----------------------------------------------------
