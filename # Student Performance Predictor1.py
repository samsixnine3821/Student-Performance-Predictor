# Student Performance Predictor (Interactive Version)
# Python 3 + scikit-learn

import pandas as pd
from sklearn.linear_model import LogisticRegression

# --------------------------------
# 1. Training dataset
# --------------------------------
data = {
    "study_hours": [2, 4, 6, 8, 10, 1, 3, 5, 7, 9],
    "attendance": [60, 65, 70, 80, 90, 50, 55, 75, 85, 95],
    "previous_score": [45, 50, 60, 70, 85, 40, 48, 65, 78, 88],
    "pass_exam": [0, 0, 1, 1, 1, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[["study_hours", "attendance", "previous_score"]]
y = df["pass_exam"]

# --------------------------------
# 2. Train the model
# --------------------------------
model = LogisticRegression()
model.fit(X, y)

# --------------------------------
# 3. User input
# --------------------------------
print("\n🎓 Student Performance Predictor")
print("--------------------------------")

study_hours = float(input("Enter study hours per day: "))
attendance = float(input("Enter attendance percentage (0-100): "))
previous_score = float(input("Enter previous exam score (0-100): "))

# --------------------------------
# 4. Make prediction
# --------------------------------
student_data = [[study_hours, attendance, previous_score]]
prediction = model.predict(student_data)

# --------------------------------
# 5. Output result
# --------------------------------
print("\n📊 Prediction Result:")

if prediction[0] == 1:
    print("✅ The model predicts: PASS")
else:
    print("❌ The model predicts: FAIL")

print("\n(Note: This is a simple educational model, not a real grading system!)")
