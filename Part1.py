#!/usr/bin/env python
# coding: utf-8

# In[1]:


# 1. Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sns.set(style='whitegrid')

# 2. Data Loading & Inspection
df = pd.read_csv('AI_Generated_Art_Popularity.csv')
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())
print("Duplicates:", df.duplicated().sum())

# 3. Data Cleaning & Preparation
# Drop duplicates and missing values if any
df = df.drop_duplicates()
df = df.dropna()


# In[2]:


# 4. Exploratory Data Analysis (EDA)
num_cols = ['Views','Comments', 'Price (USD)', 'Shares', 'Likes']

# Distribution plots for numeric features
for col in num_cols:
    plt.figure(figsize=(10, 5))
    sns.histplot(df[col], bins=30, kde=True, color='dodgerblue')
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

# Count plots for categorical features
cat_cols = ['Platform', 'Style', 'Creator_Type']
for col in cat_cols:
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x=col, order=df[col].value_counts().index, palette='pastel')
    plt.title(f'Countplot of {col}')
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# Boxplot: Price by Platform
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x='Platform', y='Price (USD)', palette='Set3')
plt.title('Price by Platform')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()


# In[11]:


# 5. Feature Selection and Scaling
df_encoded = pd.get_dummies(df, columns = cat_cols)
X_num = df[num_cols]  # Features: Views, Likes, Shares, Comments, Price (USD)
X = pd.concat([X_num, df_encoded.drop(columns = num_cols + ['Engagement_Score'] + ['Artwork_ID'], errors = 'ignore')], axis = 1)
y = df['Engagement_Score']
print(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Model Training & Hyperparameter Tuning
# Random Forest
rf = RandomForestRegressor(random_state=42)
rf_params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
rf_grid = GridSearchCV(rf, rf_params, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
rf_grid.fit(X_train_scaled, y_train)
rf_best = rf_grid.best_estimator_
rf_pred = rf_best.predict(X_test_scaled)
rf_rmse = mean_squared_error(y_test, rf_pred, squared=False)
rf_r2 = r2_score(y_test, rf_pred)
print(f"Random Forest best params: {rf_grid.best_params_}")

#LightGBM
lgbm = LGBMRegressor(random_state=42)
lgbm_params = {'n_estimators': [100, 200],'learning_rate': [0.05, 0.1],'max_depth': [3, 5]}
lgbm_grid = GridSearchCV(lgbm, lgbm_params, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
lgbm_grid.fit(X_train_scaled, y_train)
lgbm_best = lgbm_grid.best_estimator_
lgbm_pred = lgbm_best.predict(X_test_scaled)
lgbm_rmse = mean_squared_error(y_test, lgbm_pred, squared=False)
lgbm_r2 = r2_score(y_test, lgbm_pred)
print(f"LightGBM best params: {lgbm_grid.best_params_}")

# Extra Trees
etr = ExtraTreesRegressor(random_state=42)
etr_params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
etr_grid = GridSearchCV(etr, etr_params, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
etr_grid.fit(X_train_scaled, y_train)
etr_best = etr_grid.best_estimator_
etr_pred = etr_best.predict(X_test_scaled)
etr_rmse = mean_squared_error(y_test, etr_pred, squared=False)
etr_r2 = r2_score(y_test, etr_pred)
print(f"Extra Trees best params: {etr_grid.best_params_}")

xgb = XGBRegressor(random_state=42, verbosity=0)
xgb_params = {'n_estimators': [100, 200],'learning_rate': [0.05, 0.1],'max_depth': [3, 5]}
xgb_grid = GridSearchCV(xgb, xgb_params, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
xgb_grid.fit(X_train_scaled, y_train)
xgb_best = xgb_grid.best_estimator_
xgb_pred = xgb_best.predict(X_test_scaled)
xgb_rmse = mean_squared_error(y_test, xgb_pred, squared=False)
xgb_r2 = r2_score(y_test, xgb_pred)
print(f"XGBoost Regression best params: {xgb_grid.best_params_}")

def print_metrics(name, y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} - RMSE: {rmse:.4f}, R2: {r2:.4f}")

print_metrics("Random Forest", y_test, rf_pred)
# Removed Gradient Boosting print because gbr_pred undefined
print_metrics("Extra Trees", y_test, etr_pred)
print_metrics("LightGBM", y_test, lgbm_pred)
print_metrics("XGBoost", y_test, xgb_pred)

# 8. Voting Ensemble of the best models
voting_regressor = VotingRegressor(
    estimators=[
        ('rf', rf_best),
        ('lgbm', lgbm_best),
        ('etr', etr_best),
        ('xgb', xgb_best)
    ],
    n_jobs=-1
)

voting_regressor.fit(X_train_scaled, y_train)
voting_pred = voting_regressor.predict(X_test_scaled)

print_metrics("Voting Regressor", y_test, voting_pred)

# 9. Predict Engagement Score from user input
def get_user_input_and_predict():
    print("Please provide the following inputs:\n")

    views = float(input("Views: "))
    likes = float(input("Likes: "))
    shares = float(input("Shares: "))
    comments = float(input("Comments: "))
    price = float(input("Price (USD): "))

    platforms = ['DevianArt', 'Foundation', 'Instagram']
    styles = ['Abstract', 'Cyberpunk', 'Futuristic', 'Pixel Art', 'Potriat', 'Surreal']
    creator_types = ['AI MOdel', 'Hybrid', 'Individual']

    platform = input(f"Platform {platforms}: ")
    style = input(f"Style {styles}: ")
    creator_type = input(f"Creator Type {creator_types}: ")

    input_data = {
        'Views': views,
        'Likes': likes,
        'Shares': shares,
        'Comments': comments,
        'Price_(USD)': price,
        'Platform_DevianArt': 0,
        'Platform_Foundation': 0,
        'Platform_Instagram': 0,
        'Style_Abstract': 0,
        'Style_Cyberpunk': 0,
        'Style_Futuristic': 0,
        'Style_Pixel Art': 0,
        'Style_Potriat': 0,
        'Style_Surreal': 0,
        'Creator_Type_AI MOdel': 0,
        'Creator_Type_Hybrid': 0,
        'Creator_Type_Individual': 0
    }

    input_data[f'Platform_{platform}'] = 1
    input_data[f'Style_{style}'] = 1
    input_data[f'Creator_Type_{creator_type}'] = 1

    user_df = pd.DataFrame([input_data])
    user_df_aligned = user_df.reindex(columns=X.columns, fill_value=0)

    user_scaled = scaler.transform(user_df_aligned)
    predicted_score = voting_regressor.predict(user_scaled)[0]

    print(f"\n🎯 Predicted Engagement Score: {predicted_score:.4f}")

get_user_input_and_predict()


# In[4]:


# 9. Visualization of Results (adding Voting Regressor scatter)
plt.figure(figsize=(10, 7))
plt.scatter(y_test, rf_pred, alpha=0.5, label='Random Forest')
plt.scatter(y_test, etr_pred, alpha=0.5, label='Extra Trees')
plt.scatter(y_test, lgbm_pred, alpha=0.5, label='LightGBM')
plt.scatter(y_test, xgb_pred, alpha=0.5, label='XGBoost')
plt.scatter(y_test, voting_pred, alpha=0.7, label='Voting Regressor', marker='X', color='black')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual Engagement Score')
plt.ylabel('Predicted Engagement Score')
plt.title('Actual vs Predicted Engagement Score')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# 10. Feature Importance plots remain unchanged
importances_rf = pd.Series(rf_best.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
importances_rf.plot(kind='barh', color='steelblue')
plt.title('Random Forest Feature Importances')
plt.xlabel('Importance')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

importances_etr = pd.Series(etr_best.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
importances_etr.plot(kind='barh', color='coral')
plt.title('Extra Trees Feature Importances')
plt.xlabel('Importance')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()


# 10. Feature Importance from Random Forest (example)
importances_rf = pd.Series(rf_best.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
importances_rf.plot(kind='barh', color='steelblue')
plt.title('Random Forest Feature Importances')
plt.xlabel('Importance')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# Feature Importance from Extra Trees
importances_etr = pd.Series(etr_best.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
importances_etr.plot(kind='barh', color='coral')
plt.title('Extra Trees Feature Importances')
plt.xlabel('Importance')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()


# In[15]:


import seaborn as sns
sns.histplot(df['Engagement_Score'], bins=20)


# In[19]:


df['Log_Engagement'] = np.log1p(df['Engagement_Score'])
sns.histplot(df['Log_Engagement'], bins=20)


# In[21]:


sns.heatmap(df.corr(), annot = True)


# In[23]:


df['Log_Views'] = np.log1p(df['Views'])
df['Log_Likes'] = np.log1p(df['Likes'])
sns.heatmap(df.corr(), annot= True)


# In[31]:


df['Like_Rate'] = df['Likes'] / df['Views'].replace(0, 1)
df['Share_Rate'] = df['Shares'] / df['Views'].replace(0, 1)
df['Comment_Rate'] = df['Comments'] / df['Views'].replace(0, 1)
df.drop(columns = ['Log_Views'] + ['Log_Likes'])


# In[33]:


sns.heatmap(df.corr(), annot = True)


# In[35]:


sns.histplot(df['Likes'])


# In[39]:


sns.histplot(df['Views'])


# In[41]:


sns.histplot(df['Shares'])


# In[ ]:




