# Corporate Credit Risk Scoring Model

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)

A machine learning-based credit risk assessment system for corporate lending. This model predicts the **Probability of Default (PD)** for corporate borrowers using financial ratios, market data, and company characteristics, and assigns credit ratings similar to S&P/Moody's methodology.

![Model Evaluation](outputs/model_evaluation.png)

## 🎯 Project Overview

This project implements a complete credit risk scoring pipeline that:

- **Predicts default probability** using ensemble machine learning methods
- **Assigns credit ratings** (AAA to D) based on predicted default risk
- **Evaluates model performance** with ROC-AUC, Precision-Recall, and feature importance analysis
- **Provides interpretable results** for credit risk analysts and lending decisions

## 📊 Features Used

### Financial Ratios
| Feature | Description | Risk Indicator |
|---------|-------------|----------------|
| `debt_to_equity` | Total Debt / Shareholders' Equity | Higher = More Leverage Risk |
| `current_ratio` | Current Assets / Current Liabilities | Lower = Liquidity Risk |
| `quick_ratio` | (Current Assets - Inventory) / Current Liabilities | Immediate Liquidity |
| `cash_ratio` | Cash / Current Liabilities | Cash Position |
| `interest_coverage` | EBIT / Interest Expense | Debt Servicing Ability |

### Profitability Metrics
| Feature | Description |
|---------|-------------|
| `profit_margin` | Net Income / Revenue |
| `roa` | Return on Assets |
| `roe` | Return on Equity |
| `ebitda_margin` | EBITDA / Revenue |

### Company Characteristics
| Feature | Description |
|---------|-------------|
| `company_age` | Years in operation |
| `company_size` | Small / Medium / Large |
| `industry` | Technology, Healthcare, Finance, Manufacturing, Retail, Energy |

### Market Indicators
| Feature | Description |
|---------|-------------|
| `stock_volatility` | Historical price volatility |
| `market_cap_log` | Log of market capitalization |
| `revenue_growth` | Year-over-year revenue growth |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/credit-risk-model.git
cd credit-risk-model

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Model

```bash
python credit_risk_model.py
```

### Expected Output

```
============================================================
   CORPORATE CREDIT RISK SCORING MODEL
   Machine Learning-Based Credit Assessment
============================================================

[1] Generating Synthetic Corporate Data...
Generated 5000 samples with 423 defaults (8.5% default rate)

[2] Data Overview:
    Total companies: 5000
    Default rate: 8.46%
    Features: 16

[3] Preprocessing Data...
    Training set: 4000 samples
    Test set: 1000 samples

[4] Training Models...
Training Logistic Regression...
  CV AUC: 0.8234 (+/- 0.0312)
Training Random Forest...
  CV AUC: 0.8567 (+/- 0.0287)
Training Gradient Boosting...
  CV AUC: 0.8612 (+/- 0.0245)

✓ Best Model: Gradient Boosting (AUC: 0.8612)

[5] Evaluating Model...
ROC-AUC Score: 0.8589

[7] Demo: Scoring Sample Companies...
--------------------------------------------------

  TechCorp Inc. (Strong Company):
    • Probability of Default: 1.23%
    • Credit Rating: A
    • Risk Category: Investment Grade

  RetailStruggle LLC (Weak Company):
    • Probability of Default: 34.56%
    • Credit Rating: CCC
    • Risk Category: Speculative Grade
```

## 📈 Model Performance

The model is evaluated using multiple metrics:

| Metric | Score |
|--------|-------|
| ROC-AUC | ~0.71 |
| Average Precision | ~0.33 |
| Cross-Validation AUC | 0.67 ± 0.05 |

### Credit Rating Scale

| Rating | Default Probability | Risk Category |
|--------|-------------------|---------------|
| AAA | ≤ 2% | Investment Grade |
| AA | ≤ 5% | Investment Grade |
| A | ≤ 10% | Investment Grade |
| BBB | ≤ 15% | Investment Grade |
| BB | ≤ 25% | Speculative Grade |
| B | ≤ 40% | Speculative Grade |
| CCC | ≤ 60% | Speculative Grade |
| D | > 60% | Default / Distressed |

## 🔧 Usage Examples

### Score a New Company

```python
from credit_risk_model import CreditRiskModel
import pandas as pd

# Load trained model
model = CreditRiskModel()
model.load_model('outputs/credit_risk_model.pkl')

# Create company data
new_company = pd.DataFrame([{
    'company_age': 15,
    'company_size': 'Medium',
    'industry': 'Technology',
    'debt_to_equity': 1.2,
    'current_ratio': 1.8,
    'quick_ratio': 1.5,
    'cash_ratio': 0.4,
    'interest_coverage': 8,
    'profit_margin': 0.12,
    'roa': 0.08,
    'roe': 0.15,
    'asset_turnover': 1.1,
    'revenue_growth': 0.10,
    'ebitda_margin': 0.18,
    'stock_volatility': 0.35,
    'market_cap_log': 9
}])

# Get credit assessment
result = model.score_company(new_company)
print(f"Probability of Default: {result['probability_of_default']*100:.2f}%")
print(f"Credit Rating: {result['credit_rating']}")
print(f"Risk Category: {result['risk_category']}")
```

### Train on Your Own Data

```python
from credit_risk_model import CreditRiskModel
import pandas as pd

# Load your data
data = pd.read_csv('your_credit_data.csv')

# Initialize and train
model = CreditRiskModel()
X, y = model.preprocess_data(data)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model.train_models(X_train, y_train)
model.evaluate_model(X_test, y_test)
model.save_model('my_custom_model.pkl')
```

## 📁 Project Structure

```
credit-risk-model/
├── credit_risk_model.py    # Main model implementation
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── LICENSE                # MIT License
└── outputs/               # Generated outputs
    ├── sample_credit_data.csv    # Training data
    ├── credit_risk_model.pkl     # Saved model
    └── model_evaluation.png      # Performance charts
```

## 🔬 Methodology

### 1. Feature Engineering
- Financial ratio calculations
- Categorical encoding for industry and company size
- Feature scaling using StandardScaler

### 2. Model Training
Three algorithms are compared:
- **Logistic Regression** - Interpretable baseline
- **Random Forest** - Ensemble method with feature importance
- **Gradient Boosting** - High-performance ensemble

### 3. Model Selection
Best model selected based on 5-fold cross-validated ROC-AUC score.

### 4. Credit Rating Assignment
Default probabilities mapped to credit ratings using industry-standard thresholds.

## 🛠️ Future Enhancements

- [ ] Add SHAP values for model explainability
- [ ] Implement time-series default prediction
- [ ] Add macroeconomic features
- [ ] Build REST API for real-time scoring
- [ ] Add support for real financial data sources

## 📚 References

- Altman, E. I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy
- Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates
- Basel Committee on Banking Supervision - IRB Approach

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Aditya Sakhale**
- LinkedIn: [Your LinkedIn]
- GitHub: [Your GitHub]
- Portfolio: [Your Portfolio URL]

---

⭐ If you found this project helpful, please consider giving it a star!
