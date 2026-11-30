# Bank Marketing Classification

Predicting whether a bank client will **subscribe to a term deposit** after a phone marketing campaign, using machine learning in Python. A university project covering the full workflow: data preprocessing, model training, hyperparameter tuning, ROC analysis, class imbalance, feature engineering and a Flask deployment example.

![ROC curves of the tuned models](images/roc_curves.png)
*ROC curves of the tuned models on the test set. Logistic Regression has the highest AUC (0.93).*

## Business problem

Phone marketing campaigns are expensive, and most clients say no. Only **11.3%** of clients in this dataset subscribed. A model that ranks clients by their chance of subscribing helps the bank:

- **Focus the campaign** on the clients most likely to say yes, raising conversion and lowering cost
- **Allocate staff and budget** to the most promising customer segments
- **Avoid over-contacting** clients who are unlikely to subscribe, which protects the customer relationship

## Dataset

[Bank Marketing dataset (UCI)](https://archive.ics.uci.edu/dataset/222/bank+marketing), `bank-additional-full.csv`:

- **41,188 clients** and **20 features**: client profile (age, job, marital status, education), campaign contacts (number, month, day, last-call duration), previous campaigns and economic indicators (employment rate, consumer price index, Euribor rate)
- **Target:** `y`, whether the client subscribed (yes 4,640 / no 36,548), so the classes are **imbalanced**

## Approach

| Step | What was done |
|---|---|
| **1. Preprocessing and EDA** | Train/test split (80/20) · mean imputation and scaling of numeric features · one-hot encoding of categorical features with a scikit-learn `Pipeline` and `ColumnTransformer` · box plots, correlation matrix, pair plots, age distribution |
| **2. Baseline models** | Logistic Regression, Decision Tree and K-Nearest Neighbours, evaluated with accuracy, precision, recall, F1 and ROC-AUC |
| **3. Tuning and validation** | `GridSearchCV` with 3-fold cross-validation for each model · ROC curves and AUC comparison · final model selection |
| **4. Extra challenges** | Random Forest ensemble · class imbalance handled with SMOTE oversampling plus balanced class weights · feature engineering (age groups, duration × campaign interaction, encoded education, month and weekday) |
| **5. Deployment** | Example Flask web app that loads the trained model and returns a prediction from a form |

## Results

**Baseline models (test set, macro-averaged metrics):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.911** | **0.800** | 0.702 | **0.738** | **0.935** |
| Decision Tree | 0.887 | 0.721 | **0.732** | 0.726 | 0.732 |
| KNN | 0.901 | 0.757 | 0.701 | 0.724 | 0.873 |

**After tuning:** ROC-AUC of **0.93** (Logistic Regression), **0.92** (Decision Tree) and **0.91** (KNN). Logistic Regression was selected for its top AUC, stable cross-validation results and interpretability.

**Ensemble and imbalance (Random Forest):**

| Experiment | ROC-AUC | Recall on "yes" | F1 on "yes" |
|---|---:|---:|---:|
| Random Forest | **0.943** | 0.51 | 0.57 |
| Random Forest + SMOTE + class weights | — | **0.67** | **0.62** |
| Random Forest, original features | — | 0.48 | 0.55 |
| Random Forest, engineered features | — | 0.52 | 0.57 |

### Key findings

- **Random Forest** gave the best overall discrimination (**ROC-AUC 0.943**), slightly ahead of tuned Logistic Regression (0.93).
- Accuracy alone is misleading here: about 91% accuracy is easy because 89% of clients say no. The real challenge is finding the **"yes" clients**.
- **Handling class imbalance** (SMOTE + class weights) had the biggest impact. Recall on subscribers rose from **0.48 to 0.67**, so the model finds about 2 out of 3 potential subscribers instead of half.
- **Feature engineering** gave a smaller gain (recall 0.48 → 0.52, F1 0.55 → 0.57).

<p align="center">
  <img src="images/correlation_matrix.png" width="48%" alt="Correlation matrix of numerical features">
  <img src="images/age_distribution.png" width="48%" alt="Age distribution of clients">
</p>

*Left: economic indicators (employment variation rate, Euribor, number employed) are strongly correlated with each other. Right: most clients are between 30 and 50 years old.*

## Deployment example

The notebook ends with a simple **Flask** app: it loads the saved model (`trained_model.pkl`), shows an input form and returns the prediction.

<img src="images/flask_app.png" width="600" alt="Flask web app for bank marketing prediction">

## Repository structure

```
notebooks/
  bank_marketing_classification.ipynb   full project: preprocessing, models, tuning, extras, deployment
  model_pipeline.ipynb                   compact scikit-learn preprocessing + model pipeline
data/
  bank_data.csv.gz                       original UCI dataset (compressed)
  modified_dataset.csv.gz                dataset with engineered features (compressed)
images/                                  charts used in this README
```

## How to run

```bash
git clone https://github.com/rislam21/bank-marketing-classification.git
cd bank-marketing-classification
pip install -r requirements.txt
cd notebooks
jupyter notebook bank_marketing_classification.ipynb
```

The notebook downloads the original dataset from the UCI repository. The `.csv.gz` files open directly with `pd.read_csv()`, so there's no need to unzip them.

## Tools

Python · pandas · NumPy · scikit-learn · imbalanced-learn · Matplotlib · Seaborn · Flask · Jupyter
