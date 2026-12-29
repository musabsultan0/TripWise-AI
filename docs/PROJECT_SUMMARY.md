# TripWise AI — Project Summary

## Project title
TripWise AI — Intelligent Travel Cost Prediction & Budget Planning System.

## Domain
Travel Technology / Travel Analytics.

## Problem statement
Planning a trip requires estimating several expense categories, including transport, accommodation, food and activities. TripWise AI demonstrates how a neural network can learn relationships between trip preferences and expense components to generate an estimated budget.

## Objective
Build an end-to-end multi-output ANN regression prototype and a Streamlit frontend that allows users to enter trip preferences, view estimated expense components and download a budget summary.

## Inputs
Departure city, destination, approximate distance, duration, traveller count, season, transport mode, hotel category, meal plan, activity level and booking lead time.

## Outputs
Transport expense, accommodation expense, food expense and activity expense. The total estimate is the sum of the four predicted components.

## ANN architecture
Categorical features are one-hot encoded and numerical features are standardized. The transformed features pass through Dense(128, ReLU), BatchNormalization, Dropout(0.20), Dense(64, ReLU), Dropout(0.15), Dense(32, ReLU), followed by a four-neuron linear output layer.

## Tech stack
Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, Streamlit, Plotly and Joblib.

## Evaluation
MAE, RMSE and R² are reported for total trip cost on a held-out split. Current starter metrics are only for synthetic demo data.

## Data limitation
The bundled 5,000-row dataset is generated with illustrative formulas. It is not real provider pricing and cannot establish market accuracy. A production-quality extension needs licensed, dated and sourced price observations, time-aware evaluation and documented limitations.

## Future enhancements
Real-world data integration, date/seasonality features, destination and route coverage, model comparison, prediction intervals, feature attribution, deployment and user testing.
