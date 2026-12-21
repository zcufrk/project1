import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Прогноз статуса заказа", page_icon="🛒", layout="centered")

DATA_URL = "https://raw.githubusercontent.com/beckSafarov/association-mining-esales/main/Electronic_sales_Sep2023-Sep2024.csv"

CAT_COLS = ["Gender", "Loyalty Member", "Product Type", "SKU", "Payment Method", "Shipping Type"]
NUM_COLS = ["Age", "Unit Price", "Quantity", "Purchase Month", "Purchase DayOfWeek"]
FEATURES = NUM_COLS + CAT_COLS

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

@st.cache_resource
def train_model():
    data = load_data()
    required = FEATURES + ["Order Status", "Purchase Date"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("В CSV отсутствуют необходимые столбцы: " + ", ".join(missing))

    data["Purchase Date"] = pd.to_datetime(data["Purchase Date"], errors="coerce")
    data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
    data["Unit Price"] = pd.to_numeric(data["Unit Price"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data = data.dropna(subset=["Order Status", "Purchase Date"]).copy()
    data = data[data["Order Status"].isin(["Completed", "Cancelled"])].copy()
    data["Purchase Month"] = data["Purchase Date"].dt.month
    data["Purchase DayOfWeek"] = data["Purchase Date"].dt.dayofweek
    data["Target"] = data["Order Status"].map({"Cancelled": 0, "Completed": 1}).astype(int)

    # В признаках только поля, потенциально известные при оформлении заказа.
    X = data[FEATURES].copy()
    y = data["Target"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("prep", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
        "baseline": DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test),
        "n": len(data),
        "completed_share": float(y.mean())
    }
    return model, data, metrics

st.title("🛒 Прогноз завершения заказа")
st.write("Укажите характеристики заказа. Программа вернёт **1**, если модель прогнозирует завершение покупки, и **0**, если прогнозирует отмену.")

try:
    with st.spinner("Загружаю данные с GitHub и обучаю модель…"):
        model, data, metrics = train_model()
except Exception as e:
    st.error(f"Не удалось загрузить данные или обучить модель: {e}")
    st.stop()

st.success(f"Модель обучена на {metrics['n']:,} заказах из GitHub.".replace(",", " "))

with st.form("order_form"):
    st.subheader("Характеристики заказа")
    c1, c2 = st.columns(2)
    age = c1.number_input("Возраст покупателя", min_value=18, max_value=100, value=35)
    gender_options = sorted(data["Gender"].dropna().astype(str).unique().tolist())
    gender = c2.selectbox("Пол", gender_options)
    loyalty_options = sorted(data["Loyalty Member"].dropna().astype(str).unique().tolist())
    loyalty = c1.selectbox("Участник программы лояльности", loyalty_options)
    product_options = sorted(data["Product Type"].dropna().astype(str).unique().tolist())
    product = c2.selectbox("Тип товара", product_options)
    sku_options = sorted(data["SKU"].dropna().astype(str).unique().tolist())
    sku = c1.selectbox("SKU", sku_options)
    payment_options = sorted(data["Payment Method"].dropna().astype(str).unique().tolist())
    payment = c2.selectbox("Способ оплаты", payment_options)
    shipping_options = sorted(data["Shipping Type"].dropna().astype(str).unique().tolist())
    shipping = c1.selectbox("Способ доставки", shipping_options)
    unit_price = c2.number_input("Цена за единицу", min_value=0.0, value=float(data["Unit Price"].median()), step=1.0)
    quantity = c1.number_input("Количество", min_value=1, max_value=100, value=1)
    purchase_date = c2.date_input("Дата заказа", value=pd.Timestamp.today().date())
    submitted = st.form_submit_button("Предсказать статус заказа", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "Age": age,
        "Unit Price": unit_price,
        "Quantity": quantity,
        "Purchase Month": purchase_date.month,
        "Purchase DayOfWeek": purchase_date.weekday(),
        "Gender": gender,
        "Loyalty Member": loyalty,
        "Product Type": product,
        "SKU": sku,
        "Payment Method": payment,
        "Shipping Type": shipping
    }], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, list(model.classes_).index(1)])
    st.divider()
    st.subheader("Результат прогнозирования")
    if prediction == 1:
        st.success("**1 — прогноз: заказ будет завершён (Completed).**")
    else:
        st.warning("**0 — прогноз: заказ будет отменён (Cancelled).**")
    st.metric("Вероятность завершения заказа", f"{probability:.1%}")
    st.caption("Это прогноз модели, а не подтверждённый фактический статус заказа.")

with st.expander("Качество модели на тестовой выборке"):
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c.metric("Базовая Accuracy", f"{metrics['baseline']:.3f}")
    st.write("Модель обучена на 75% данных и проверена на отложенных 25%. Результат может быть близок к базовой модели: это означает, что признаки датасета слабо предсказывают статус заказа.")
    st.write("Кодировка целевой переменной: Completed = 1, Cancelled = 0.")
