"""
Corporate Credit Risk Scoring Model
====================================
A machine learning-based credit risk assessment system for corporate lending.

Author: Aditya Sakhale
Project: Portfolio - Corporate Credit Risk Scoring

This model predicts the probability of default (PD) for corporate borrowers
using financial ratios, market data, and company characteristics.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import os

warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('seaborn-v0_8-whitegrid')


class CreditRiskModel:
    """
    Corporate Credit Risk Scoring Model
    
    This class implements a complete credit risk assessment pipeline including:
    - Data preprocessing and feature engineering
    - Model training with multiple algorithms
    - Model evaluation and comparison
    - Credit score generation (similar to S&P/Moody's ratings)
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        self.rating_thresholds = {
            'AAA': 0.02, 'AA': 0.05, 'A': 0.10, 'BBB': 0.15,
            'BB': 0.25, 'B': 0.40, 'CCC': 0.60, 'D': 1.0
        }
    
    def generate_synthetic_data(self, n_samples=5000, random_state=42):
        """
        Generate synthetic corporate credit data for demonstration.
        
        Features include:
        - Financial ratios (leverage, profitability, liquidity)
        - Company characteristics (size, age, industry)
        - Market indicators
        """
        np.random.seed(random_state)
        
        # Company characteristics
        company_age = np.random.exponential(15, n_samples).clip(1, 100)
        company_size = np.random.choice(['Small', 'Medium', 'Large'], n_samples, p=[0.4, 0.35, 0.25])
        industry = np.random.choice(
            ['Technology', 'Healthcare', 'Finance', 'Manufacturing', 'Retail', 'Energy'],
            n_samples, p=[0.2, 0.15, 0.15, 0.2, 0.15, 0.15]
        )
        
        # Generate base risk score first (determines if company is risky)
        base_risk = np.random.beta(2, 8, n_samples)  # Skewed toward low risk
        
        # Financial ratios - correlated with base risk
        debt_to_equity = (base_risk * 8 + np.random.exponential(0.5, n_samples)).clip(0, 10)
        current_ratio = ((1 - base_risk) * 2 + np.random.lognormal(0.2, 0.3, n_samples)).clip(0.2, 5)
        interest_coverage = ((1 - base_risk) * 15 + np.random.lognormal(0.5, 0.5, n_samples)).clip(0.1, 50)
        profit_margin = ((1 - base_risk) * 0.25 - 0.05 + np.random.normal(0, 0.05, n_samples)).clip(-0.5, 0.5)
        roa = ((1 - base_risk) * 0.15 - 0.02 + np.random.normal(0, 0.03, n_samples)).clip(-0.3, 0.3)
        roe = ((1 - base_risk) * 0.25 - 0.05 + np.random.normal(0, 0.05, n_samples)).clip(-0.5, 0.5)
        asset_turnover = np.random.lognormal(0, 0.5, n_samples).clip(0.1, 5)
        
        # Working capital metrics
        cash_ratio = ((1 - base_risk) * 0.5 + np.random.exponential(0.15, n_samples)).clip(0, 2)
        quick_ratio = current_ratio * np.random.uniform(0.6, 0.95, n_samples)
        
        # Growth metrics
        revenue_growth = ((1 - base_risk) * 0.15 - 0.05 + np.random.normal(0, 0.1, n_samples)).clip(-0.5, 1)
        ebitda_margin = ((1 - base_risk) * 0.25 + np.random.normal(0, 0.05, n_samples)).clip(-0.2, 0.5)
        
        # Market indicators
        stock_volatility = (base_risk * 0.8 + np.random.exponential(0.15, n_samples)).clip(0.05, 1.5)
        market_cap_log = ((1 - base_risk) * 6 + 6 + np.random.normal(0, 1.5, n_samples)).clip(4, 14)
        
        # Adjust base risk for company size
        size_adjustment = np.where(company_size == 'Large', -0.05,
                                   np.where(company_size == 'Medium', 0, 0.05))
        adjusted_risk = (base_risk + size_adjustment).clip(0, 1)
        
        # Generate binary default labels with ~10% default rate
        default = (np.random.random(n_samples) < adjusted_risk * 0.8).astype(int)
        
        # Create DataFrame
        data = pd.DataFrame({
            'company_age': company_age,
            'company_size': company_size,
            'industry': industry,
            'debt_to_equity': debt_to_equity,
            'current_ratio': current_ratio,
            'quick_ratio': quick_ratio,
            'cash_ratio': cash_ratio,
            'interest_coverage': interest_coverage,
            'profit_margin': profit_margin,
            'roa': roa,
            'roe': roe,
            'asset_turnover': asset_turnover,
            'revenue_growth': revenue_growth,
            'ebitda_margin': ebitda_margin,
            'stock_volatility': stock_volatility,
            'market_cap_log': market_cap_log,
            'default': default
        })
        
        print(f"Generated {n_samples} samples with {default.sum()} defaults ({default.mean()*100:.1f}% default rate)")
        return data
    
    def preprocess_data(self, data, fit=True):
        """
        Preprocess the data for model training.
        
        - Encode categorical variables
        - Scale numerical features
        - Handle missing values
        """
        df = data.copy()
        
        # Separate target if present
        if 'default' in df.columns:
            y = df['default']
            df = df.drop('default', axis=1)
        else:
            y = None
        
        # Encode categorical variables
        categorical_cols = ['company_size', 'industry']
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        
        # Scale numerical features
        if fit:
            # Store feature names during training
            self.feature_names = df.columns.tolist()
            X = self.scaler.fit_transform(df)
        else:
            # Ensure columns match training data for prediction
            for col in self.feature_names:
                if col not in df.columns:
                    df[col] = 0
            # Reorder columns to match training
            df = df[self.feature_names]
            X = self.scaler.transform(df)
        
        return X, y
    
    def train_models(self, X_train, y_train):
        """
        Train multiple models and compare performance.
        """
        print("\n" + "="*60)
        print("Training Credit Risk Models")
        print("="*60)
        
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, class_weight='balanced', random_state=42
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, max_depth=10, class_weight='balanced', 
                random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, max_depth=5, random_state=42
            )
        }
        
        # Train and evaluate each model
        results = {}
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            # Fit model
            model.fit(X_train, y_train)
            
            results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        # Select best model
        best_name = max(results, key=lambda x: results[x]['cv_mean'])
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        print(f"\n✓ Best Model: {best_name} (AUC: {results[best_name]['cv_mean']:.4f})")
        
        return results
    
    def evaluate_model(self, X_test, y_test, output_dir='outputs'):
        """
        Comprehensive model evaluation with visualizations.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print(f"Model Evaluation: {self.best_model_name}")
        print("="*60)
        
        # Predictions
        y_pred = self.best_model.predict(X_test)
        y_prob = self.best_model.predict_proba(X_test)[:, 1]
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Non-Default', 'Default']))
        
        # ROC-AUC
        roc_auc = roc_auc_score(y_test, y_prob)
        print(f"ROC-AUC Score: {roc_auc:.4f}")
        
        # Create visualization figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                    xticklabels=['Non-Default', 'Default'],
                    yticklabels=['Non-Default', 'Default'])
        axes[0, 0].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        axes[0, 1].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], 'k--', linewidth=1)
        axes[0, 1].fill_between(fpr, tpr, alpha=0.3)
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curve', fontsize=12, fontweight='bold')
        axes[0, 1].legend(loc='lower right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap_score = average_precision_score(y_test, y_prob)
        axes[1, 0].plot(recall, precision, 'g-', linewidth=2, label=f'AP = {ap_score:.3f}')
        axes[1, 0].fill_between(recall, precision, alpha=0.3, color='green')
        axes[1, 0].set_xlabel('Recall')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
        axes[1, 0].legend(loc='upper right')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Feature Importance
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
        else:
            importances = np.abs(self.best_model.coef_[0])
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=True).tail(10)
        
        axes[1, 1].barh(importance_df['feature'], importance_df['importance'], color='steelblue')
        axes[1, 1].set_xlabel('Importance')
        axes[1, 1].set_title('Top 10 Feature Importances', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/model_evaluation.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Evaluation plots saved to {output_dir}/model_evaluation.png")
        
        return {
            'roc_auc': roc_auc,
            'average_precision': ap_score,
            'confusion_matrix': cm
        }
    
    def assign_credit_rating(self, probability_of_default):
        """
        Convert probability of default to credit rating (S&P-style).
        """
        for rating, threshold in self.rating_thresholds.items():
            if probability_of_default <= threshold:
                return rating
        return 'D'
    
    def score_company(self, company_data):
        """
        Score a single company and return credit assessment.
        """
        X, _ = self.preprocess_data(company_data, fit=False)
        
        prob_default = self.best_model.predict_proba(X)[:, 1][0]
        rating = self.assign_credit_rating(prob_default)
        
        return {
            'probability_of_default': prob_default,
            'credit_rating': rating,
            'risk_category': 'Investment Grade' if rating in ['AAA', 'AA', 'A', 'BBB'] else 'Speculative Grade'
        }
    
    def save_model(self, filepath='credit_risk_model.pkl'):
        """Save the trained model and scaler."""
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'rating_thresholds': self.rating_thresholds
        }
        joblib.dump(model_data, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='credit_risk_model.pkl'):
        """Load a trained model."""
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.rating_thresholds = model_data['rating_thresholds']
        print(f"✓ Model loaded from {filepath}")


def main():
    """
    Main execution pipeline for the Credit Risk Model.
    """
    print("\n" + "="*60)
    print("   CORPORATE CREDIT RISK SCORING MODEL")
    print("   Machine Learning-Based Credit Assessment")
    print("="*60)
    
    # Initialize model
    model = CreditRiskModel()
    
    # Generate synthetic data
    print("\n[1] Generating Synthetic Corporate Data...")
    data = model.generate_synthetic_data(n_samples=5000)
    
    # Display sample statistics
    print("\n[2] Data Overview:")
    print(f"    Total companies: {len(data)}")
    print(f"    Default rate: {data['default'].mean()*100:.2f}%")
    print(f"    Features: {len(data.columns) - 1}")
    
    # Save sample data
    os.makedirs('outputs', exist_ok=True)
    data.to_csv('outputs/sample_credit_data.csv', index=False)
    print("    ✓ Sample data saved to outputs/sample_credit_data.csv")
    
    # Preprocess data
    print("\n[3] Preprocessing Data...")
    X, y = model.preprocess_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Training set: {len(X_train)} samples")
    print(f"    Test set: {len(X_test)} samples")
    
    # Train models
    print("\n[4] Training Models...")
    model.train_models(X_train, y_train)
    
    # Evaluate best model
    print("\n[5] Evaluating Model...")
    metrics = model.evaluate_model(X_test, y_test)
    
    # Save model
    print("\n[6] Saving Model...")
    model.save_model('outputs/credit_risk_model.pkl')
    
    # Demo: Score a sample company
    print("\n[7] Demo: Scoring Sample Companies...")
    print("-" * 50)
    
    # Create sample companies for demonstration
    sample_companies = pd.DataFrame([
        {
            'company_age': 25, 'company_size': 'Large', 'industry': 'Technology',
            'debt_to_equity': 0.5, 'current_ratio': 2.5, 'quick_ratio': 2.0,
            'cash_ratio': 0.8, 'interest_coverage': 15, 'profit_margin': 0.20,
            'roa': 0.12, 'roe': 0.18, 'asset_turnover': 0.9,
            'revenue_growth': 0.15, 'ebitda_margin': 0.25, 'stock_volatility': 0.2,
            'market_cap_log': 11
        },
        {
            'company_age': 5, 'company_size': 'Small', 'industry': 'Retail',
            'debt_to_equity': 3.5, 'current_ratio': 0.8, 'quick_ratio': 0.5,
            'cash_ratio': 0.1, 'interest_coverage': 1.5, 'profit_margin': -0.05,
            'roa': -0.02, 'roe': -0.10, 'asset_turnover': 1.5,
            'revenue_growth': -0.10, 'ebitda_margin': 0.02, 'stock_volatility': 0.6,
            'market_cap_log': 6
        }
    ])
    
    company_names = ['TechCorp Inc. (Strong Company)', 'RetailStruggle LLC (Weak Company)']
    
    for i, (_, company) in enumerate(sample_companies.iterrows()):
        result = model.score_company(pd.DataFrame([company]))
        print(f"\n  {company_names[i]}:")
        print(f"    • Probability of Default: {result['probability_of_default']*100:.2f}%")
        print(f"    • Credit Rating: {result['credit_rating']}")
        print(f"    • Risk Category: {result['risk_category']}")
    
    print("\n" + "="*60)
    print("   MODEL TRAINING COMPLETE!")
    print("="*60)
    print("\nOutputs saved to 'outputs/' directory:")
    print("  • sample_credit_data.csv - Training data")
    print("  • credit_risk_model.pkl - Trained model")
    print("  • model_evaluation.png - Performance visualizations")
    print("\n")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = main()
