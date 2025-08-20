# Linear Regression--------- linearregression.py
import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
#--------------------------------------------------------------
def RMSE(actual,predicted):
  return (np.sqrt(np.mean((actual-predicted)**2)))
#--------------------------------------------------------------
salarydataset= pd.read_csv("Position_Salaries.csv")
x=salarydataset['Level']
y=salarydataset['Salary']
#--------------------Split the data set into training data set and Testing Data Set ------------ 
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.3)
train_data = pd.concat([x_train , y_train], axis = 1)
test_data = pd.concat([x_train , y_train], axis = 1)
train_data.head()
#-------------------Create the Linear Regression Model-----------------
simple_linear_regression_model = linear_model.LinearRegression()
simple_linear_regression_model.fit(pd.DataFrame(x),y)
predicted=simple_linear_regression_model.predict(pd.DataFrame(x))
#-------------------Visualise the model and the points ---------------
plt.scatter(x,y)
plt.plot(x,predicted,color="red")
plt.show()
#------------------Performance Mesurement-----Coefficient of Determination and Root Mean Square Error 
simple_linear_regression_model.score(pd.DataFrame(x), y)
residuals = (y- predicted)
rsquare = r2_score(y, predicted)
rmserror=RMSE(y,predicted)
print("R2 Score=",rsquare)
print("RMSE =",rmserror)
#---------------------------------------------Thank You----------------------
