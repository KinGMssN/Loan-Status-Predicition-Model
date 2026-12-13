<div align="center">

<img src="assets/hero.svg" alt="Animated approval gauge swinging between reject and approve" width="100%"/>

# 🏦 Loan Status Prediction System

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=3DDC97&center=true&vCenter=true&width=640&lines=Applicant+details+in...;Linear+SVM+inside...;Loan+Approved+or+Rejected%3F+Prediction+out!)](https://git.io/typing-svg)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-plots-4C72B0)
![Colab](https://img.shields.io/badge/Google_Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Test_accuracy-79.2%25-3DDC97)

**A binary classifier that predicts whether a home-loan application will be approved, from 11 applicant details.**

</div>

---

## 📖 Overview

A lender has to decide quickly which applicants are likely to be approved. This project learns that decision from past applications: it cleans the data, turns the categories into numbers, and trains a **Support Vector Machine (linear kernel)** to predict `Loan_Status`.

> ⚠️ Educational project only. Features such as gender and marital status should not drive real lending decisions, and many countries restrict their use.

## 🗂️ Dataset

**Loan Prediction** data from Dream Housing Finance, a home-loan company with customers in urban, semi-urban and rural areas.

| Property | Value |
|---|---|
| Rows | 614 applications, 13 columns |
| After removing rows with missing values | 480 applications |
| Features used | 11 (`Loan_ID` is dropped) |
| Target | `Loan_Status`: `Y` approved (encoded `1`), `N` rejected (encoded `0`) |

| Feature | Meaning |
|---|---|
| `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed` | Applicant background |
| `ApplicantIncome`, `CoapplicantIncome` | Income of the applicant and co-applicant |
| `LoanAmount` | Loan amount (in thousands) |
| `Loan_Amount_Term` | Loan term in months |
| `Credit_History` | `1` if the credit history meets guidelines, else `0` |
| `Property_Area` | Rural, Semiurban or Urban |

**Source:** the [Loan Prediction III practice problem](https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/) on Analytics Vidhya. Check the site's terms before redistributing the CSV.

### 🔍 At a glance

<p align="center">
  <img src="assets/dataset_insights.svg" alt="Animated approval rates by property area and education, plus key dataset facts" width="100%"/>
</p>

- **Credit history is the only strong signal.** Its correlation with `Loan_Status` is about 0.5; every other numeric column is within 0.1 of zero.
- **Location matters.** Semiurban applicants are approved most often (about 78%), rural the least (about 61%).
- **The classes are imbalanced.** About 69% of applicants are approved, so a model that always says "approved" would already score about 69%.

<table>
  <tr>
    <td align="center"><b>Correlation heatmap</b><br/><img src="assets/correlation_heatmap.png" alt="Correlation heatmap of numeric columns" width="100%"/></td>
    <td align="center"><b>Property area</b><br/><img src="assets/countplot_property_area.png" alt="Loan status by property area" width="100%"/></td>
    <td align="center"><b>Education</b><br/><img src="assets/countplot_education.png" alt="Loan status by education" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><b>Married</b><br/><img src="assets/countplot_married.png" alt="Loan status by marital status" width="100%"/></td>
    <td align="center"><b>Gender</b><br/><img src="assets/countplot_gender.png" alt="Loan status by gender" width="100%"/></td>
    <td align="center"><b>Self employed</b><br/><img src="assets/countplot_self_employed.png" alt="Loan status by self-employment" width="100%"/></td>
  </tr>
</table>

In the count plots, `0` is rejected and `1` is approved.

## 🔄 Pipeline

<p align="center">
  <img src="assets/pipeline.svg" alt="Animated pipeline from loading data to evaluating accuracy" width="100%"/>
</p>

1. **Load** `Loan Dataset.csv` with pandas and inspect it (`shape`, `describe()`, `isnull().sum()`).
2. **Clean** by dropping every row with a missing value (614 rows become 480).
3. **Encode** the text categories as numbers, and turn `3+` dependents into `4`.
4. **Explore** with seaborn count plots and a correlation heatmap.
5. **Split** into 90% train and 10% test, stratified by `Loan_Status` (`random_state=42`): 432 and 48 applicants.
6. **Train** `svm.SVC(kernel='linear')` and **evaluate** with `accuracy_score`.

### 🧹 Data preparation

<p align="center">
  <img src="assets/preparation.svg" alt="Animated missing values per column and label encoding rules" width="100%"/>
</p>

## 📈 Results

<p align="center">
  <img src="assets/metrics.svg" alt="Animated accuracy bars and a grid of the 48 test applicants" width="100%"/>
</p>

| Set | Applicants | Accuracy |
|---|:---:|:---:|
| Training | 432 | **80.32%** |
| Test | 48 | **79.17%** |

The two scores are close, so the model is not overfitting. It beats the roughly 69% "always approve" baseline by about 10 points.

> ⚠️ The test set holds only 48 applicants, so one extra right or wrong prediction moves accuracy by about 2 points. Treat 79.2% as a rough estimate.

## 🔮 Try it

```python
# one applicant from the test set (columns in the same order as training)
applicant = X_test.iloc[[0]]
prediction = classifier.predict(applicant)

print('Loan Approved' if prediction[0] == 1 else 'Loan Rejected')
```

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas seaborn matplotlib scikit-learn jupyter
jupyter notebook Loan_Status_Predicition.ipynb
```

1. Download the dataset from [Analytics Vidhya](https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/) and save the training file as `Loan Dataset.csv` in the project folder.
2. The notebook reads from `/content/Loan Dataset.csv`, which is the Google Colab path. If you run locally, change it:
   ```python
   loan_dataset = pd.read_csv('Loan Dataset.csv')
   ```

## 📁 Project structure

```
.
├── Loan_Status_Predicition.ipynb   # full workflow
├── Loan Dataset.csv                # dataset (download, see above)
├── assets/
│   ├── hero.svg                    # animated banner
│   ├── pipeline.svg                # animated pipeline
│   ├── preparation.svg             # animated cleaning + encoding
│   ├── dataset_insights.svg        # animated dataset facts
│   ├── metrics.svg                 # animated results
│   ├── correlation_heatmap.png     # from the notebook
│   └── countplot_*.png             # 5 count plots from the notebook
└── README.md
```

## 🛠️ Ideas for improvement

- **Keep more data:** dropping rows with missing values removes 21.8% of the dataset. Fill them instead (median for numbers, most common value for categories).
- **Scale the features:** `ApplicantIncome` runs into the tens of thousands while most columns are 0 or 1, which matters for an SVM. Try `StandardScaler`.
- **Encode `Property_Area` with one-hot columns:** the 0, 1, 2 coding implies an order that does not exist. Also convert `Dependents` to an integer column explicitly.
- **Use cross-validation** instead of a single 48-applicant test set, and report precision, recall and a confusion matrix. Wrongly approving a loan costs more than wrongly rejecting one.
- **Compare models:** Logistic Regression, Random Forest, and an RBF-kernel SVM with tuned `C`.
- **Review fairness:** test whether the model behaves differently by gender or marital status, or drop those columns.
- **Add a predictive system** that takes one applicant's values, encodes them the same way, and prints the decision.

## 🙏 Acknowledgements

Dataset from the Loan Prediction practice problem by Analytics Vidhya, based on Dream Housing Finance applications.

<div align="center">

⭐ If you found this useful, consider starring the repo.

</div>
