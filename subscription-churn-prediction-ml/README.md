# Subscription Churn Prediction – Machine Learning Classification Project

This project predicts whether a user will churn (leave a subscription service) or stay, using Logistic Regression. It is a beginner-friendly classification project and demonstrates a complete ML workflow without needing external CSV files.

---

## Project Objective

Predict customer churn (1 = churn, 0 = stay) based on:

- months_active  
- logins_per_week  
- support_tickets  
- payment_issues  
- plan_level (1 = Basic, 2 = Standard, 3 = Premium)

---

## Dataset

The dataset is created directly inside the Python script (no CSV required), making the project simple and portable.  
It contains 10 sample users with realistic subscription behavior.

---

## Machine Learning Model

- Algorithm: Logistic Regression  
- Type: Binary classification  
- Goal: Predict customer churn

---

## Steps in the Project

1. Create a small synthetic dataset inside Python  
2. Split the data into training and testing sets  
3. Train a Logistic Regression model  
4. Make predictions on test data  
5. Evaluate the model using:  
   - Accuracy Score  
   - Confusion Matrix  
   - Classification Report (precision, recall, F1-score)  
6. Visualize results with a confusion matrix heatmap

---