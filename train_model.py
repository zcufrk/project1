"""Обучение модели прогноза успеха покупки.
Запуск: python train_model.py  (нужен файл DATAset.csv рядом)
Сохраняет обученный пайплайн в model.pkl
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib

df = pd.read_csv('DATAset.csv')
df['target'] = (df['Order Status'] == 'Completed').astype(int)

# Total Price = Unit Price * Quantity (утечка) -> исключаем
features = ['Age', 'Gender', 'Loyalty Member', 'Product Type', 'Payment Method',
            'Unit Price', 'Quantity', 'Shipping Type', 'Add-on Total']
cat_cols = ['Gender', 'Loyalty Member', 'Product Type', 'Payment Method', 'Shipping Type']
num_cols = ['Age', 'Unit Price', 'Quantity', 'Add-on Total']

X, y = df[features], df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

model = Pipeline([
    ('prep', ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ('num', StandardScaler(), num_cols),
    ])),
    ('clf', RandomForestClassifier(n_estimators=100, max_depth=8,
                                   random_state=42, class_weight='balanced')),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test, pred), 4))
print('ROC-AUC:', round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4))
print(classification_report(y_test, pred, target_names=['Отмена (0)', 'Успех (1)']))

joblib.dump(model, 'model.pkl')
print('model.pkl сохранён')
