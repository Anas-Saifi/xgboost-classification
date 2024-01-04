# XGBoost classification pipeline
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from xgboost import XGBClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                      subsample=0.9, colsample_bytree=0.9, eval_metric='logloss')
param_dist = {'max_depth': [3, 4, 5, 6, 8], 'learning_rate': [0.03, 0.05, 0.1],
              'n_estimators': [200, 300, 500]}
search = RandomizedSearchCV(model, param_dist, n_iter=10, cv=5, scoring='roc_auc')
search.fit(X_train, y_train)
best = search.best_estimator_
pred = best.predict(X_test)
print('Best params:', search.best_params_)
print('Accuracy:', accuracy_score(y_test, pred))
print('ROC-AUC:', roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]))
print(classification_report(y_test, pred))
