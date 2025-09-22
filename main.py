import pandas as pd
import numpy as np

data = pd.read_csv('train.csv')
print(data.head())


features = ['LotArea', 'YearBuilt', 'BedroomAbvGr', 'FullBath']
x = data[features]
y = data['SalePrice']

print (x.isnull().sum())
x = x.fillna(x.mean())

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.3, random_state = 42)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'Mean Squared Error: {mse:.2f}')
print(f'R^2 Score: {r2:.2f}')

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Реальная цена')
plt.ylabel('Предсказанная цена')
plt.title('Реальные vs Предсказанные цены на недвижимость')
plt.tight_layout()
plt.show()


coefficients = pd.DataFrame({'Feature': features, 'Coefficient': model.coef_})
plt.figure(figsize=(10, 6))
sns.barplot(x='Coefficient', y='Feature', data=coefficients)
plt.title('Важность признаков')
plt.tight_layout()
plt.show()

import streamlit as st
st.title("House Price Prediction")
st.write(model.predict([[1500, 2000, 3, 2]]))