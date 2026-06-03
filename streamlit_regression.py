
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

BASE_PATH = "/content/drive/MyDrive/ANN_CLASSIFICATION/"

## Load Models

regression_model = tf.keras.models.load_model(BASE_PATH + 'regressionModel.h5')

## Load Scaler, Encoders

with open(BASE_PATH + 'label_encoder_gender.pkl','rb') as file:
  label_encoder_gender = pickle.load(file)

with open(BASE_PATH + 'onehot_encoder_geo.pkl','rb') as file:
  onehot_encoder_geo = pickle.load(file)

with open(BASE_PATH + 'scaler.pkl','rb') as file:
  scaler = pickle.load(file)


## Streamlit UI
st.title("Customer Salary Prediction")

## Inputs

crdt_score = st.number_input('Credit Score')

geo = st.selectbox(
    'Geography',
    onehot_encoder_geo.categories_[0]
)

gendeer = st.selectbox(
    'Gender',
    label_encoder_gender.classes_
)

agee = st.slider('Age', 18, 100)

tenuree = st.slider('Tenure', 0, 10)

exited = st.selectbox('Exited',[0,1])

balancee = st.number_input('Balance')

num_of_productss = st.slider('Number of Products', 1, 4)

has_crdt_card = st.selectbox(
    'Has Credit Card',
    [0,1]
)

is_activee_member = st.selectbox(
    'Is Active Member',
    [0,1]
)

## Convert input into DF

input_data_1 = pd.DataFrame({
    'CreditScore': [crdt_score],
    'Gender': [label_encoder_gender.transform([gendeer])[0]],
    'Age': [agee],
    'Tenure': [tenuree],
    'Balance': [balancee],
    'NumOfProducts': [num_of_productss],
    'HasCrCard': [has_crdt_card],
    'IsActiveMember': [is_activee_member],
    'Exited': [exited]
})

## One-Hot Encode Geo

encoded_geo = onehot_encoder_geo.transform([[geo]])
encoded_geo_df = pd.DataFrame(encoded_geo.toarray(),columns=onehot_encoder_geo.get_feature_names_out(['Geography']))


## Combine Dataframes input_data_1 and encoded geo

input_data_1 = pd.concat([input_data_1.reset_index(drop=True),encoded_geo_df],axis=1)

## Scale input data

scaled_input_data = scaler.transform(input_data_1)

## Prediction

salary_prediction = regression_model.predict(scaled_input_data)

st.write(f'Predicted Salary: {salary_prediction[0][0]:.2f}')
