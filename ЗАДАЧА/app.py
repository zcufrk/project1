import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Electronic Sales Analytics", page_icon="📊", layout="wide")

CSV_URL = "https://raw.githubusercontent.com/beckSafarov/association-mining-esales/main/Electronic_sales_Sep2023-Sep2024.csv"

@st.cache_data(show_spinner="Загружаю датасет с GitHub…")
def load_data():
    return pd.read_csv(CSV_URL)

st.title("📊 Аналитика продаж электроники")
st.caption("Интерактивный дашборд · данные загружаются напрямую из GitHub")

try:
    df = load_data()
    source_note = "Источник: публичный CSV на GitHub"
except Exception as exc:
    st.warning("Не удалось автоматически загрузить CSV с GitHub. Можно загрузить файл вручную.")
    uploaded = st.file_uploader("Выберите CSV-файл датасета", type=["csv"])
    if uploaded is None:
        st.stop()
    df = pd.read_csv(uploaded)
    source_note = "Источник: загруженный CSV-файл"

df.columns = [str(c).strip() for c in df.columns]
st.caption(source_note)

# Standardize likely date-column variants without changing the source data.
date_col = next((c for c in ["Purchase Date", "Date", "Order Date"] if c in df.columns), None)
if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

numeric_candidates = ["Total Price", "Unit Price", "Quantity", "Rating", "Add-on Total", "Age"]
for col in numeric_candidates:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

status_col = "Order Status" if "Order Status" in df.columns else None
price_col = "Total Price" if "Total Price" in df.columns else None

with st.sidebar:
    st.header("Фильтры")
    filtered = df.copy()
    if "Product Type" in filtered.columns:
        vals = sorted(filtered["Product Type"].dropna().astype(str).unique())
        selected = st.multiselect("Тип продукта", vals, default=vals)
        if selected:
            filtered = filtered[filtered["Product Type"].astype(str).isin(selected)]
    if status_col:
        vals = sorted(filtered[status_col].dropna().astype(str).unique())
        selected_status = st.multiselect("Статус заказа", vals, default=vals)
        if selected_status:
            filtered = filtered[filtered[status_col].astype(str).isin(selected_status)]
    if date_col and filtered[date_col].notna().any():
        min_date = filtered[date_col].min().date()
        max_date = filtered[date_col].max().date()
        date_range = st.date_input("Период", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start, end = date_range
            filtered = filtered[filtered[date_col].dt.date.between(start, end)]

st.subheader("Ключевые показатели")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Количество записей", f"{len(filtered):,}".replace(",", " "))
if status_col:
    completed = filtered[status_col].astype(str).str.lower().eq("completed").sum()
    c2.metric("Завершённые заказы", f"{completed:,}".replace(",", " "))
    c3.metric("Доля завершённых", f"{completed / len(filtered):.1%}" if len(filtered) else "—")
else:
    c2.metric("Столбцов", len(filtered.columns))
    c3.metric("Пропуски", f"{int(filtered.isna().sum().sum()):,}".replace(",", " "))
if price_col:
    c4.metric("Средняя сумма заказа", f"{filtered[price_col].mean():,.2f}" if filtered[price_col].notna().any() else "—")
else:
    c4.metric("Пропуски", f"{int(filtered.isna().sum().sum()):,}".replace(",", " "))

tab1, tab2, tab3, tab4 = st.tabs(["Обзор", "Исследование данных", "Модель", "Таблица данных"])

with tab1:
    left, right = st.columns(2)
    if status_col:
        counts = filtered[status_col].fillna("Не указано").astype(str).value_counts().rename_axis("Статус").reset_index(name="Количество")
        left.plotly_chart(px.pie(counts, names="Статус", values="Количество", title="Распределение статусов заказов", hole=.35), use_container_width=True)
    if "Product Type" in filtered.columns:
        prod = filtered["Product Type"].fillna("Не указано").astype(str).value_counts().reset_index()
        prod.columns = ["Тип продукта", "Количество"]
        right.plotly_chart(px.bar(prod, x="Тип продукта", y="Количество", title="Заказы по типам продуктов"), use_container_width=True)
    if date_col and filtered[date_col].notna().any():
        ts = filtered.dropna(subset=[date_col]).set_index(date_col).resample("ME").size().reset_index(name="Количество заказов")
        st.plotly_chart(px.line(ts, x=date_col, y="Количество заказов", markers=True, title="Динамика количества заказов"), use_container_width=True)

with tab2:
    st.markdown("#### Числовые характеристики")
    nums = filtered.select_dtypes(include="number")
    if not nums.empty:
        st.dataframe(nums.describe().T, use_container_width=True)
        chosen_num = st.selectbox("Распределение показателя", nums.columns)
        st.plotly_chart(px.histogram(filtered, x=chosen_num, nbins=30, title=f"Распределение: {chosen_num}"), use_container_width=True)
    else:
        st.info("В датасете нет числовых столбцов после обработки.")
    st.markdown("#### Пропущенные значения")
    missing = filtered.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing):
        miss_df = missing.rename_axis("Столбец").reset_index(name="Пропуски")
        st.plotly_chart(px.bar(miss_df, x="Столбец", y="Пропуски", title="Пропущенные значения"), use_container_width=True)
    else:
        st.success("В отфильтрованных данных пропусков нет.")

with tab3:
    st.markdown("#### Классификация статуса заказа")
    st.write("Демонстрационная логистическая регрессия оценивает, насколько признаки из датасета позволяют различать статусы заказов. Это учебная оценка, а не готовая система принятия решений.")
    if not status_col:
        st.info("Для обучения модели требуется столбец Order Status.")
    else:
        model_df = df.dropna(subset=[status_col]).copy()
        y = model_df[status_col].astype(str)
        if y.nunique() < 2 or len(model_df) < 30:
            st.info("Недостаточно данных или классов для обучения модели.")
        else:
            excluded = [status_col, "Customer ID", "SKU"]
            X = model_df.drop(columns=[c for c in excluded if c in model_df.columns])
            if date_col and date_col in X.columns:
                X[date_col] = X[date_col].astype("int64", errors="ignore")
                X[date_col] = X[date_col].where(model_df[date_col].notna(), other=pd.NA)
            # Convert lists/objects to stable strings for one-hot encoding.
            for c in X.select_dtypes(include=["object"]).columns:
                X[c] = X[c].fillna("Не указано").astype(str)
            num_cols = X.select_dtypes(include="number").columns.tolist()
            cat_cols = [c for c in X.columns if c not in num_cols]
            transformers = []
            if num_cols:
                transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols))
            if cat_cols:
                transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
            if transformers:
                test_size = st.slider("Доля тестовой выборки", 0.15, 0.40, 0.25, 0.05)
                try:
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
                    pipe = Pipeline([("prep", ColumnTransformer(transformers)), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])
                    pipe.fit(X_train, y_train)
                    pred = pipe.predict(X_test)
                    a, b = st.columns(2)
                    a.metric("Accuracy", f"{accuracy_score(y_test, pred):.3f}")
                    if y.nunique() == 2:
                        try:
                            proba = pipe.predict_proba(X_test)[:, 1]
                            b.metric("ROC-AUC", f"{roc_auc_score((y_test == pipe.classes_[1]).astype(int), proba):.3f}")
                        except Exception:
                            b.metric("ROC-AUC", "н/д")
                    else:
                        b.metric("Классов", y.nunique())
                    labels = list(pipe.classes_)
                    cm = confusion_matrix(y_test, pred, labels=labels)
                    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
                    st.markdown("**Матрица ошибок**")
                    st.dataframe(cm_df, use_container_width=True)
                    st.caption("Метрики рассчитаны на отложенной тестовой выборке. Результат зависит от состава данных и выбранных признаков.")
                except Exception as e:
                    st.error(f"Не удалось обучить модель: {e}")

with tab4:
    st.dataframe(filtered, use_container_width=True, height=480)
    st.download_button("Скачать отфильтрованные данные (CSV)", filtered.to_csv(index=False).encode("utf-8-sig"), "electronic_sales_filtered.csv", "text/csv")

with st.expander("О датасете и ограничениях"):
    st.write(f"Размер исходного набора: {df.shape[0]:,} строк × {df.shape[1]} столбцов.")
    st.write("Дашборд автоматически читает публичный CSV из GitHub. Если источник недоступен, можно загрузить CSV вручную. Результаты модели носят учебный характер; статистические связи не доказывают причинность.")
