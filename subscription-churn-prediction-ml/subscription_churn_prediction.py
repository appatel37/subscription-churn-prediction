import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# Step 1: Create dataset directly in Python (NO CSV)
data = {
    "months_active":    [1, 3, 6, 2, 12, 8, 4, 10, 5, 7],
    "logins_per_week":  [1, 2, 5, 1, 7, 4, 3, 6, 2, 5],
    "support_tickets":  [2, 1, 0, 3, 0, 1, 2, 0, 2, 1],
    "payment_issues":   [1, 0, 0, 2, 0, 0, 1, 0, 1, 0],
    "plan_level":       [1, 1, 3, 1, 3, 2, 2, 3, 2, 2],
    # 1 = churned, 0 = stayed
    "churn":            [1, 1, 0, 1, 0, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)
print("First rows:")
print(df.head())

# Step 2: Features (X) and Target (y)
X = df[["months_active", "logins_per_week", "support_tickets", "payment_issues", "plan_level"]]
y = df["churn"]

print("\nFeatures (X):")
print(X.head())
print("\nTarget (y):")
print(y.head())

# Step 3: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\nShapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Step 4: Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

print("\nModel training complete.")

# Step 5: Predictions
y_pred = model.predict(X_test)
print("\nPredictions:", y_pred.tolist())
print("Actual:     ", y_test.tolist())

# Step 6: Evaluation
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n--- Evaluation ---")
print("Accuracy:", acc)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 7: Simple visualization – confusion matrix heatmap
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.xticks([0, 1], ["Stay (0)", "Churn (1)"])
plt.yticks([0, 1], ["Stay (0)", "Churn (1)"])
plt.show()