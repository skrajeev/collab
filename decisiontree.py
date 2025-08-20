# Program for Decision Tree ------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import precision_score, \
    recall_score, confusion_matrix, classification_report, \
    accuracy_score, f1_score,ConfusionMatrixDisplay
import matplotlib.pyplot as plt
#------------------Read the data set------------------------------------
featurenames = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
diabetesdataset = pd.read_csv('diabetes.csv')

# -----------Split the dataset into features and target variable-----------
x = diabetesdataset.iloc[:, 0:8]
y = diabetesdataset.iloc[:, 8]
#print(y.tolist())
# ----------Split the dataset into training and testing sets---------------
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
ynew=(y_test.tolist()).count(0)
print("number of 0s=",ynew)
# --------------Fit the logistic regression model--------------------------
decisiontreemodel = DecisionTreeClassifier(max_depth=5)
decisiontreemodel.fit(x_train, y_train)

# -------------Do predictions with the model--------------------
y_pred = decisiontreemodel.predict(x_test)

#------------------Performance of the model-------------------------
conf_matrix = confusion_matrix(y_test, y_pred)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('F1 score:', f1_score(y_test, y_pred))
print('Recall:', recall_score(y_test, y_pred))
print('Precision:', precision_score(y_test, y_pred))
print('\n clasification report:\n', classification_report(y_test,y_pred))
conf_matrix = confusion_matrix(y_test, y_pred)
dfig = plt.figure(figsize=(10,10))
plot_tree(decisiontreemodel, max_depth=1,
                   feature_names=featurenames,
                   class_names=['Without Diabetes',"With Diabetes"],
                   filled=True)
conf_matrix_display_object=ConfusionMatrixDisplay(conf_matrix, display_labels = ['not Diabetes', 'Diabetes'])
conf_matrix_display_object.plot()
conf_matrix_display_object.ax_.set(
                title='Confusion Matrix for Diabetes Prediction',
                xlabel='Predicted label',
                ylabel='Actual label')
plt.show()
#-------------------------------Thank You---------------------------------------------
