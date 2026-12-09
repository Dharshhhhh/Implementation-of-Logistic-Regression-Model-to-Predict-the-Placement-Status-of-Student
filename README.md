# Implementation-of-Logistic-Regression-Model-to-Predict-the-Placement-Status-of-Student

## AIM:
To write a program to implement the the Logistic Regression Model to Predict the Placement Status of Student.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Load the student placement dataset and remove unnecessary attributes such as serial number and salary.

2.Preprocess the data by checking for missing values and converting categorical variables into numerical form using label encoding.

3.Separate the dataset into input features and target variable, then split it into training and testing datasets.

4.Train the Logistic Regression model using the training data.

5.Predict the placement status of students and evaluate the model performance using accuracy and classification report.

## Program:
```
/*
Program to implement the the Logistic Regression Model to Predict the Placement Status of Student.
Developed by: Dharshini R
RegisterNumber:  212224220023
*/
# 1. Import required libraries
import pandas as pd
import numpy as np

# 2. Load dataset
data = pd.read_csv("C:/Users/admin/ML/DATASET-20260129/Placement_Data.csv")

# 3. Create a copy and drop unnecessary columns
data1 = data.copy()
data1.drop(["sl_no", "salary"], axis=1, inplace=True)

# 4. Check for missing and duplicate values
print("Missing values:\n", data1.isnull().sum())
print("Duplicate rows:", data1.duplicated().sum())

# 5. Label Encoding for categorical columns
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
categorical_cols = [
    "gender", "ssc_b", "hsc_b", "hsc_s",
    "degree_t", "workex", "specialisation", "status"
]

for col in categorical_cols:
    data1[col] = le.fit_transform(data1[col])

# 6. Split features (X) and target (Y)
X = data1.drop("status", axis=1)
Y = data1["status"]

# 7. Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=0
)

# 8. Train Logistic Regression model
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(solver="liblinear")
lr.fit(X_train, Y_train)

# 9. Prediction on test data
Y_pred = lr.predict(X_test)

# 10. Model evaluation
from sklearn.metrics import accuracy_score, classification_report

print("Accuracy:", accuracy_score(Y_test, Y_pred))
print("\nClassification Report:\n")
print(classification_report(Y_test, Y_pred))

# 11. Predict for a new student (NO WARNING VERSION)
sample_student = pd.DataFrame(
    [[1, 80, 1, 90, 1, 1, 90, 1, 0, 85, 1, 85]],
    columns=X.columns
)

prediction = lr.predict(sample_student)
print("Prediction (1 = Placed, 0 = Not Placed):", prediction)

```

## Output:
<img width="768" height="637" alt="image" src="https://github.com/user-attachments/assets/188fbd44-1268-4cbf-82ed-cc5cbba11fb4" />



## Result:
Thus the program to implement the the Logistic Regression Model to Predict the Placement Status of Student is written and verified using python programming.
