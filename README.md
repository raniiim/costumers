# 📉 Telecom Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to leave (churn), with a web app for live predictions.

🔗 **Live app:** [predictorchurn.streamlit.app](https://predictorchurn.streamlit.app)

## Project goal

Identify customers at risk of churning so that a company can take action to retain them. This is a binary classification problem (`Churn`: Yes / No).

## Dataset

- **Size:** 7,043 customers, 20 features and 1 target
- **Features:** demographics, services subscribed (phone, internet, streaming...), contract type, payment method, tenure, monthly and total charges

## Methodology

1. **Data preparation**
   - Converted `TotalCharges` to numeric and handled missing values
   - Removed `customerID`
   - Encoded categorical variables
   - Scaled numerical variables (`tenure`, `MonthlyCharges`, `TotalCharges`)
   - Train/test split
2. **Model comparison** using 5-fold cross-validation on the training set:
   Logistic Regression, SVM, Random Forest and KNN
3. **Final model selection** based on F1-score and ROC-AUC, since the classes are imbalanced and accuracy alone is misleading
4. **Evaluation** on the held-out test set
5. **Deployment** with Streamlit Community Cloud

## Results

### Cross-validation (training set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.762 | 0.535 | 0.766 | **0.630** | **0.843** |
| SVM | 0.744 | 0.511 | 0.782 | 0.618 | 0.829 |
| Random Forest | 0.787 | 0.629 | 0.478 | 0.543 | 0.816 |
| KNN | 0.762 | 0.557 | 0.498 | 0.525 | 0.767 |

**Best model: Logistic Regression.** Random Forest has the highest accuracy, but it misses more than half of the churners (recall 0.478), which is not suitable for churn detection.


### Key drivers of churn

[Fill in from your coefficients, for example: month-to-month contracts and fiber optic internet increase churn, while long tenure and two-year contracts reduce it.]

## Repository content

| File | Description |
|---|---|
| `customers.ipynb` | Full notebook: preparation, model comparison, evaluation |
| `app.py` | Streamlit web application |
| `churn_model.joblib` | Trained Logistic Regression model |
| `scaler.joblib` | Fitted scaler used for numerical features |
| `columns.joblib` | Column order expected by the model |
| `num_cols.joblib` | List of scaled numerical columns |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Tech stack

Python, pandas, scikit-learn, Streamlit, joblib, Google Colab

## Author

[Your name]
