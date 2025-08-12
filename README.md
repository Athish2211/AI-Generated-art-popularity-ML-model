# AI-Generated Art Popularity Prediction

## 📌 Overview
This project uses **machine learning models** to predict the **popularity (Engagement Score)** of AI-generated artworks based on metadata such as **views, likes, shares, comments, price, platform, style, and creator type**.  
It also includes classification models to categorize artworks into **High** or **Low Engagement** levels.

The workflow includes:
- **Exploratory Data Analysis (EDA)** for insights and trends.
- **Feature engineering** and encoding of categorical variables.
- **Multiple regression models** to predict engagement score.
- **Classification models** to predict engagement level.
- **Model evaluation** using RMSE, R², and Accuracy.
- **Feature importance analysis**.
- **Visualizations** for better interpretability.

---

## 📂 Project Structure
```
.
├── Part1.py                # Main regression pipeline with Voting Ensemble
├── Part2.py                # Extended experiments with multiple models and classification
├── AI_Generated_Art_Popularity.csv  # Dataset (not included here)
└── README.md               # Project documentation
```

---

## ⚙️ Features
- **Regression Models**:
  - Random Forest Regressor
  - LightGBM Regressor
  - Extra Trees Regressor
  - XGBoost Regressor
  - Gradient Boosting Regressor
  - ElasticNet Regression
  - Linear Regression
  - Voting Regressor (ensemble of best models)
  
- **Classification Models**:
  - Random Forest Classifier
  - Logistic Regression

- **Evaluation Metrics**:
  - **Regression**: RMSE, R² Score
  - **Classification**: Accuracy, Confusion Matrix, Classification Report

- **Visualizations**:
  - Distribution plots
  - Count plots for categorical data
  - Correlation heatmaps
  - Boxplots by platform/style
  - Pair plots
  - Actual vs Predicted scatter plots
  - Feature importance bar charts

---

## 📊 Dataset
**File:** `AI_Generated_Art_Popularity.csv`  
**Columns:**
- `Views` — Number of times the artwork was viewed.
- `Likes` — Number of likes received.
- `Shares` — Number of shares.
- `Comments` — Number of comments.
- `Price (USD)` — Price of the artwork.
- `Platform` — Platform where the art was posted.
- `Style` — Art style.
- `Creator_Type` — Who created the art (AI model, hybrid, individual).
- `Engagement_Score` — Popularity score (target variable).

---

## 🛠 Installation
```bash
# Clone repository
git clone https://github.com/your-username/ai-art-popularity.git
cd ai-art-popularity

# Install dependencies
pip install -r requirements.txt
```

---

## 📦 Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
lightgbm
xgboost
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost
```

---

## 🚀 Usage
### 1️⃣ Run Regression Models
```bash
python Part1.py
```
This will:
- Load and preprocess data
- Train multiple regression models
- Evaluate performance
- Show feature importance and visualizations
- Allow user input for **predicting engagement score** of new artworks

### 2️⃣ Run Extended Analysis
```bash
python Part2.py
```
This will:
- Perform additional EDA
- Test alternative regression models
- Train classification models to label artworks as "High" or "Low" engagement
- Evaluate classification performance

---

## 📈 Example Output
```
Random Forest best params: {'n_estimators': 200, 'max_depth': None}
Random Forest - RMSE: 12.3456, R2: 0.8765
Voting Regressor - RMSE: 10.9876, R2: 0.8923
🎯 Predicted Engagement Score: 75.4321
```

---

## 📌 Future Improvements
- Include image-based features extracted using CNNs.
- Add time-of-posting and seasonal trends.
- Deploy as a **web app** using Streamlit or Flask.
- Use SHAP values for more explainable predictions.

---

## 📜 License
This project is licensed under the **MIT License**.
