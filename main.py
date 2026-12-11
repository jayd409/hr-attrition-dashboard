#!/usr/bin/env python3
import sys
sys.path.insert(0, 'src')

import numpy as np
from attrition_data import generate_hr_data
from model import train, predict, feature_importance, accuracy, auc, precision_recall
from attrition_charts import build_dashboard
from database import save_to_db, query

df = generate_hr_data(n=2000)
save_to_db(df, 'employees')

# Prepare features for logistic regression
feature_cols = ['age', 'tenure_yrs', 'salary', 'perf_score', 'satisfaction',
                'overtime_hrs', 'distance_miles', 'promotions_3yr', 'training_hrs']
# Engineered features: any overtime, first-year employee, department and level flags
feat = df[feature_cols].copy()
feat['works_overtime'] = (df['overtime_hrs'] > 0).astype(int)
feat['first_year'] = (df['tenure_yrs'] < 1).astype(int)
import pandas as pd
feat = pd.concat([feat, pd.get_dummies(df['dept'], prefix='dept', drop_first=True, dtype=int),
                  pd.get_dummies(df['level'], prefix='level', drop_first=True, dtype=int)], axis=1)
feature_cols = list(feat.columns)
X = feat.values.astype(float)
y = df['attrited'].astype(int).values

# Hold out 20% of employees for evaluation; scale with training-set statistics
idx = np.random.default_rng(42).permutation(len(X))
cut = int(len(X) * 0.8)
tr, te = idx[:cut], idx[cut:]
mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-8
X = (X - mu) / sd

theta = train(X[tr], y[tr])
y_pred = predict(X, theta)            # scores for every employee (used in charts)
model_acc = accuracy(y[te], y_pred[te])
test_auc = auc(y[te], y_pred[te])
prec, rec = precision_recall(y[te], y_pred[te])

# Get feature importance
feat_imp = feature_importance(theta, feature_cols)

attrition_rate = df['attrited'].mean()
top_driver = feat_imp.index[0]

print(f"Attrition Rate: {attrition_rate*100:.1f}%")
print(f"Test AUC: {test_auc:.3f}")
print(f"Test precision: {prec:.1%} | recall: {rec:.1%} | accuracy: {model_acc:.1%} "
      f"(baseline {1 - y[te].mean():.1%})")
print(f"Top driver: {top_driver}")

build_dashboard(df, y, y_pred, feat_imp, test_auc, rec)

print("\n--- SQL Analytics (SQLite) ---")
attrition_by_dept = query("""
    SELECT dept,
           COUNT(*) as total_employees,
           SUM(CASE WHEN attrited = 1 THEN 1 ELSE 0 END) as attrited_count,
           ROUND(100.0 * SUM(CASE WHEN attrited = 1 THEN 1 ELSE 0 END) / COUNT(*), 1) as attrition_rate
    FROM employees
    GROUP BY dept
    ORDER BY attrition_rate DESC
""")
print("\nAttrition Rate by Department:")
print(attrition_by_dept.to_string(index=False))

attrition_by_level = query("""
    SELECT level,
           COUNT(*) as total_employees,
           SUM(CASE WHEN attrited = 1 THEN 1 ELSE 0 END) as attrited_count,
           ROUND(100.0 * SUM(CASE WHEN attrited = 1 THEN 1 ELSE 0 END) / COUNT(*), 1) as attrition_rate
    FROM employees
    GROUP BY level
    ORDER BY attrition_rate DESC
""")
print("\nAttrition Rate by Level:")
print(attrition_by_level.to_string(index=False))

salary_by_attrition = query("""
    SELECT CASE WHEN attrited = 1 THEN 'Attrited' ELSE 'Retained' END as status,
           COUNT(*) as count,
           ROUND(AVG(salary), 0) as avg_salary,
           ROUND(MIN(salary), 0) as min_salary,
           ROUND(MAX(salary), 0) as max_salary
    FROM employees
    GROUP BY attrited
""")
print("\nAverage Salary by Attrition Status:")
print(salary_by_attrition.to_string(index=False))

print("Dashboard complete!")
