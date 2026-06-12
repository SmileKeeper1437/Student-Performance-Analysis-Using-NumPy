
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.set_page_config(layout='wide')

st.title('Student Performance Prediction')

import os
import io

DATA_FILE = 'student_performance_dataset.csv'

# Load the dataset
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

if os.path.exists(DATA_FILE):
    df = load_data(DATA_FILE)
else:
    st.warning(
        "Dataset file not found. Upload `student_performance_dataset.csv` or add it to this repo root for automatic loading."
    )
    uploaded_file = st.file_uploader(
        'Upload student_performance_dataset.csv', type='csv'
    )
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.stop()

st.header('1. Data Overview')
st.write('First 5 rows of the dataset:')
st.dataframe(df.head())

st.write('Dataset Information:')
# Redirect info() to a string buffer to display in Streamlit
buffer = io.StringIO()
df.info(buf=buffer)
s = buffer.getvalue()
st.text(s)

st.write('Descriptive Statistics:')
st.dataframe(df.describe())

st.header('2. Exploratory Data Analysis (EDA)')

st.subheader('Distribution of Final Marks')
fig1, ax1 = plt.subplots(figsize=(8, 5))
sns.histplot(df['Final_Marks'], bins=20, kde=True, ax=ax1)
ax1.set_title('Distribution of Final Marks')
st.pyplot(fig1)

st.subheader('Feature Relationships with Final Marks')

def plot_scatterplot(x_col, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x=x_col, y='Final_Marks', data=df, ax=ax)
    ax.set_title(title)
    st.pyplot(fig)

plot_scatterplot('Attendance', 'Attendance vs Final Marks')
plot_scatterplot('Study_Hours', 'Study Hours vs Final Marks')
plot_scatterplot('Previous_Score', 'Previous Score vs Final Marks')

st.subheader('Correlation Matrix')
fig2, ax2 = plt.subplots(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', ax=ax2)
ax2.set_title('Correlation Matrix')
st.pyplot(fig2)

st.subheader('Box Plot of Features')
fig3, ax3 = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, ax=ax3)
plt.xticks(rotation=45)
ax3.set_title('Box Plot of Numerical Features')
st.pyplot(fig3)

st.header('3. Machine Learning Model: Linear Regression')

# Prepare data for modeling
X = df.drop('Final_Marks', axis=1)
y = df['Final_Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

st.subheader('Model Evaluation (on test set)')
y_pred = model.predict(X_test)
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.write(f"Mean Squared Error: {mse:.2f}")
st.write(f"R-squared: {r2:.2f}")

st.header('4. Predict Student Final Marks')

st.sidebar.header('Input Student Data')

def user_input_features():
    attendance = st.sidebar.slider('Attendance', 50, 100, 75)
    study_hours = st.sidebar.slider('Study_Hours', 0.5, 6.0, 3.0)
    previous_score = st.sidebar.slider('Previous_Score', 40, 100, 70)
    assignments = st.sidebar.slider('Assignments', 3, 10, 7)
    participation = st.sidebar.slider('Participation', 1, 10, 6)

    data = {
        'Attendance': attendance,
        'Study_Hours': study_hours,
        'Previous_Score': previous_score,
        'Assignments': assignments,
        'Participation': participation
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

st.subheader('User Input Features')
st.dataframe(input_df)

# Predict
prediction = model.predict(input_df)

st.subheader('Predicted Final Marks')
st.write(f'{prediction[0]:.2f}')
