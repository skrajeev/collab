# ------------Program illustrating underfitting and Overfitting-------------
from pickle import FALSE
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from scipy.interpolate import make_interp_spline,interp1d
from scipy import interpolate
from functools import reduce
import operator
# ------------------ Generate random data ------------------------
x=[[0.10292247], [0.17194261], [0.23225206], [0.29041806], [0.32525796],
[0.48836057], [0.61019117], [0.6974693], [0.7799726], [0.7800932],
[0.85262062], [0.90912484], [0.91702255],[0.92427228], [0.99836891], 
[1.06169555], [1.29389991], [1.4561457], [1.46072324], [1.52121121],
[1.52306885], [1.55855538], [1.83180922], [1.87270059], [2.15972509],
[2.20076247], [2.28034992], [2.47588455], [2.57117219], [2.60034011], 
[2.62378216], [2.7335514], [2.96207284], [2.99329242], [3.00557506], 
[3.03772426], [3.05926447], [3.31261142], [3.42116513], [3.54036289], 
[3.65996971], [3.92587981], [4.04198674], [4.1622132], [4.33088073],
[4.54660201], [4.74442769], [4.75357153], [4.82816017], [4.84954926]]
sample1=np.random.normal(0, 13, 50)
sample2=reduce(operator.concat, x)
y=sample1+sample2
#----------------------------------------------------------------
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
#print(x_train.ndim)
#---------------------Plotting Function-----------------------------------
def plot_model(x, y, y_pred, title, degree, flag):
    plt.scatter(x, y, s=20, edgecolor="black", c="darkorange", label="data")
    if flag == 1:
        plt.plot(x, y_pred, color="cornflowerblue", linewidth=2, label="model")
    else:
        xdash = np.array(x).flatten()
        ydash = np.array(y_pred).flatten()
        x_new = np.linspace(np.min(x), np.max(x), 50)
        y_new = interp1d(xdash, ydash, kind="quadratic")
        plt.plot(x_new, y_new(x_new), "red")

    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.show()
#-------------------- Linear Regression------------------------------
linear_regression_model = LinearRegression()
linear_regression_model.fit(x_train, y_train)
y_lineartest=linear_regression_model.predict(x_test)
y_lineartrain=linear_regression_model.predict(x_train)
#-------------------Polynomial Regression ----------------------------
pr = PolynomialFeatures(degree = 15)
x_polytrain=pr.fit_transform(pd.DataFrame(x_train))
poly_regression = LinearRegression()
poly_regression.fit(x_polytrain, y_train)
x_polytest=pr.fit_transform(pd.DataFrame(x_test))
y_polytrain=poly_regression.predict(x_polytrain)
y_polytest=poly_regression.predict(x_polytest)
#--------------------- Plotting the results-------------------------------
plot_model(x_train, y_train, y_lineartrain, "Linear Regression- Training Dataset",1,1)
plot_model(x_test, y_test, y_lineartest, "Linear Regression - Testing Dataset",1,1)
plot_model(x_train, y_train, y_polytrain, "Polynomial Regression (Degree {degree})",degree,0)
plot_model(x_test, y_test, y_polytest, "Polynomial Regression (Degree {degree}) - Test Set",degree,0)
#------------------------------------Thank You---------------------------------------------
