import streamlit as st
import joblib
import pandas as pd

# ================== Загрузка модели ==================
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

model = load_model()

# ================== Параметры интерфейса (как в исходном датасете) ==================
GENDERS = ['Male', 'Female']
LOYALTY = ['No', 'Yes']
PRODUCTS = ['Smartphone', 'Tablet', 'Laptop', 'Smartwatch', 'Headphones']
PAYMENTS = ['Credit Card', 'Debit Card', 'PayPal', 'Cash', 'Bank Transfer']
SHIPPING = ['Standard', 'Express', 'Overnight', 'Same Day', 'Expedited']

st.set_page_config(page_title='Прогноз успеха покупки', page_icon='🛒', layout='centered')

st.title('🛒 Прогноз успеха покупки')
st.markdown('Веб-приложение машинного обучения: введите параметры заказа — '
            'модель предскажет, завершится ли покупка (**1 — успех / 0 — отмена**).')

st.divider()

# ================== Форма ввода ==================
with st.form('prediction_form'):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input('Возраст покупателя', min_value=18, max_value=100, value=35)
        gender = st.selectbox('Пол', GENDERS)
        loyalty = st.selectbox('Участник программы лояльности', LOYALTY)
        product = st.selectbox('Тип продукта', PRODUCTS)
    with col2:
        payment = st.selectbox('Способ оплаты', PAYMENTS)
        unit_price = st.number_input('Цена за единицу, $', min_value=0.0, value=463.96, step=1.0)
        quantity = st.number_input('Количество', min_value=1, max_value=50, value=1)
        shipping = st.selectbox('Тип доставки', SHIPPING)
    addon_total = st.number_input('Сумма дополнительных товаров (Add-on Total), $',
                                  min_value=0.0, value=0.0, step=1.0)

    submitted = st.form_submit_button('🔮 Предсказать', use_container_width=True)

# ================== Предсказание ==================
if submitted:
    input_df = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Loyalty Member': loyalty,
        'Product Type': product,
        'Payment Method': payment,
        'Unit Price': unit_price,
        'Quantity': quantity,
        'Shipping Type': shipping,
        'Add-on Total': addon_total,
    }])

    prediction = int(model.predict(input_df)[0])
    proba = float(model.predict_proba(input_df)[0][1])

    st.divider()
    if prediction == 1:
        st.success(f'### ✅ Результат: **1 — покупка удалась** (вероятность успеха: {proba:.1%})')
    else:
        st.error(f'### ❌ Результат: **0 — покупка не удалась** (вероятность успеха: {proba:.1%})')

    with st.expander('Показать введённые данные'):
        st.dataframe(input_df, use_container_width=True)

st.divider()
st.caption('Модель: Random Forest Classifier, обучена на DATAset.csv (20 000 заказов). '
           'Загрузка: `pip install -r requirements.txt` → `streamlit run app.py`')
