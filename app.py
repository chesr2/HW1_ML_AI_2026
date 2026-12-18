
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).parent / 'model.pickle'


@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as file:
        return pickle.load(file)


if not MODEL_PATH.exists():
    st.error('Поместите model.pickle рядом с app.py.')
    st.stop()

model = load_model()
features = list(model.feature_names_in_)

st.title('Цена подержанного автомобиля')
st.caption('Линейная регрессия на числовых признаках.')

with st.form('car'):
    left, right = st.columns(2)
    with left:
        year = st.number_input('Год выпуска', min_value=1900, value=2014)
        km_driven = st.number_input('Пробег, км', min_value=0, value=70000)
        mileage = st.number_input('Топливная экономичность, км/л или км/кг', min_value=0.0, value=19.37)
    with right:
        engine = st.number_input('Объём двигателя, см³', min_value=1, value=1248)
        max_power = st.number_input('Мощность, bhp', min_value=0.0, value=81.86)
        seats = st.number_input('Число мест', min_value=1, value=5)
    submitted = st.form_submit_button('Предсказать')

if submitted:
    car = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
    }])
    prediction = model.predict(car[features])[0]
    st.metric('Прогноз цены', str(prediction))

st.subheader('Прогноз по файлу')
uploaded = st.file_uploader('CSV с автомобилями', type='csv')
if uploaded is None:
    st.info('Загрузите числовые признаки без обозначений единиц. Образец есть в cars.csv.')
else:
    try:
        batch = pd.read_csv(uploaded)
        missing = [column for column in features if column not in batch.columns]
        if missing:
            st.error(f"В файле нет столбцов {', '.join(missing)}.")
        else:
            batch['predicted_price'] = model.predict(batch[features])
            st.dataframe(batch, hide_index=True)
            st.download_button(
                'Скачать прогнозы',
                data=batch.to_csv(index=False).encode('utf-8'),
                file_name='predictions.csv',
                mime='text/csv',
                on_click='ignore',
            )
    except ValueError:
        st.error('Загрузите непустой CSV с числовыми признаками.')

st.subheader('Распределения в трейне')
cars = pd.read_csv(Path(__file__).parent / 'cars.csv')
column = st.selectbox('Признак', ['selling_price', 'km_driven', 'max_power'])

fig, ax = plt.subplots()
ax.hist(cars[column], bins=25)
ax.set_xlabel(column)
ax.set_ylabel('Число автомобилей')
st.pyplot(fig)
plt.close(fig)

st.subheader('Коэффициенты')
coefs = pd.Series(model.named_steps['linearregression'].coef_, index=features)
fig, ax = plt.subplots()
ax.bar(coefs.index, coefs.values)
ax.tick_params(axis='x', labelrotation=30)
ax.set_ylabel('Коэффициент')
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption('Коэффициенты относятся к стандартизированным признакам.')
