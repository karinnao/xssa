# Hotel Booking Cancellation Analysis

A predictive modeling project that classifies whether a hotel booking will be canceled, using the public Hotel Booking Demand dataset (119,390 bookings, 32 features)The goal is to help hotel management anticipate cancellations to improve room availability planning, pricing, and revenue management

## Project overview

1. **Data loading & inspection** – shape, dtypes, target distribution (`is_canceled`: ~62.9% not canceled / 37.1% canceled)
2. **Missing value analysis** – `agent`/`company` are mostly missing for structural reasons (direct, non-agency bookings); `country`/`children` have minimal missingness and are simply imputed
3. **Leakage removal** – `reservation_status` and `reservation_status_date` are dropped, since they are only known after the booking outcome, and would let the model "cheat."
4. **Feature engineering** – new variables `total_guests`, `total_nights`, `has_agent`, `has_company`, and `is_family` are created to consolidate fragmented raw fields into more informative predictors
5. **Data cleaning** – rows with zero guests or a negative Average Daily Rate (`adr`) are removed as logical data errors (<0.15% of rows)
6. **Exploratory Data Analysis** – cancellation rate broken down by hotel type, market segment, lead time, special requests, deposit type, and seasonality
7. **Outlier handling** – a custom `OutlierClipper` transformer winsorizes numeric features at the 1st/99th percentiles instead of deleting extreme rows
8. **Customer segmentation** – K-Means clustering (k=4, chosen via inertia + silhouette score) groups bookings into behavioral segments (e.g. "high-risk repeat cancellers," "early planners," "high-value guests")
9. **Model training** – four classifiers are trained inside `sklearn` `Pipeline`s with `ColumnTransformer` preprocessing (median imputation → outlier clipping → scaling for numeric features; constant imputation → one-hot encoding for categorical features), tuned with `RandomizedSearchCV` (3-fold CV, ROC AUC scoring):
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Gradient Boosted Trees
10. **Evaluation** – accuracy, precision, recall, F1-score, ROC AUC, confusion matrices, ROC curves, and train-vs-test overfitting check
11. **Feature importance** – extracted for the tree-based models to identify the strongest cancellation drivers

## Results

| Model | Accuracy | Precision | Recall | F1-score | ROC AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.876 | 0.908 | 0.740 | 0.816 | **0.949** |
| Gradient Boosted Trees | 0.858 | 0.837 | 0.768 | 0.801 | 0.934 |
| Decision Tree | 0.848 | 0.813 | 0.766 | 0.789 | 0.924 |
| Logistic Regression | 0.819 | 0.812 | 0.667 | 0.732 | 0.899 |

**Random Forest** is the best-performing model overall on the held-out test set, and remains the strongest candidate even after accounting for the (modest) overfitting observed during the train-vs-test comparison

Key EDA/segmentation findings:
- City hotels cancel more often than resort hotels; `Groups` bookings are highest risk, `Direct`/`Complementary` are most reliable
- Longer `lead_time` is one of the strongest single predictors of cancellation
- More `total_of_special_requests` and `booking_changes` correlate with lower cancellation risk (more "invested" guests)
- Non-refundable deposits show unusually high cancellation rates, likely reflecting how these bookings are recorded rather than true guest intent

## Dataset

- **Source:** [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) 
- **Size:** 119,390 rows × 32 columns
- **Target:** `is_canceled` (1 = canceled, 0 = not canceled)


No license specified yet — consider adding one (e.g. MIT) if you intend for others to reuse this work
