# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


# Load dataset
data = pd.read_csv('student_marks.csv')


# Split data into feature and target
X = data[['Hours']] # Feature
y = data['Marks'] # Target


# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)


# Make predictions
y_pred = model.predict(X_test)


# Visualize results
plt.scatter(X, y, color='blue')
plt.plot(X_test, y_pred, color='red')
plt.title('Hours vs Marks Prediction')
plt.xlabel('Hours Studied')
plt.ylabel('Marks Obtained')
plt.show()


# Predict marks for user input
hours = float(input("Enter hours studied: "))
predicted_marks = model.predict([[hours]])
print(f"Predicted Marks: {predicted_marks[0]:.2f}")