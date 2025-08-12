#!/usr/bin/env python
# coding: utf-8

# In[17]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import ElasticNet

sns.set(style='whitegrid')

df = pd.read_csv('AI_Generated_Art_Popularity.csv')
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print(df.describe())

df = df.drop_duplicates()
df = df.dropna()


# In[25]:


num_cols = ['Views', 'Likes', 'Shares', 'Comments', 'Price (USD)', 'Engagement_Score']

for col in num_cols:
    plt.figure(figsize=(10, 5))
    sns.histplot(df[col], bins=30, kde=True, color='dodgerblue')
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

cat_cols = ['Platform', 'Style', 'Creator_Type']
for col in cat_cols:
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x=col, order=df[col].value_counts().index, palette='pastel')
    plt.title(f'Countplot of {col}')
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

plt.figure(figsize=(10, 7))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x='Platform', y='Price (USD)', palette='Set3')
plt.title('Price by Platform')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

plt.figure(figsize=(10, 5))
sns.boxplot(data=df, y='Engagement_Score', palette='Set3')
plt.title('Price by Platform')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

numeric_df = df.select_dtypes(include=[np.number])
sns.pairplot(numeric_df)
plt.suptitle('Pair Plot of Numeric Features', y=1.02)
plt.show()


# In[29]:


X = df[num_cols[:-1]]
y = df['Engagement_Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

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

# Gradient Boosting
gbr = GradientBoostingRegressor(random_state=42)
gbr_params = {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}
gbr_grid = GridSearchCV(gbr, gbr_params, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
gbr_grid.fit(X_train_scaled, y_train)
gbr_best = gbr_grid.best_estimator_
gbr_pred = gbr_best.predict(X_test_scaled)
gbr_rmse = mean_squared_error(y_test, gbr_pred, squared=False)
gbr_r2 = r2_score(y_test, gbr_pred)
print(f"Gradient Boosting best params: {gbr_grid.best_params_}")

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

enet = ElasticNet(max_iter=1000, random_state=42)
enet_params = {'alpha': [0.0001, 0.001, 0.01, 0.1, 1], 'l1_ratio': [0.1, 0.5, 0.7, 0.9]}
enet_grid = GridSearchCV(enet, enet_params, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
enet_grid.fit(X_train_scaled, y_train)
enet_best = enet_grid.best_estimator_
enet_pred = enet_best.predict(X_test_scaled)
enet_rmse = mean_squared_error(y_test, enet_pred, squared=False)
enet_r2 = r2_score(y_test, enet_pred)
print(f"ElasticNet best params: {enet_grid.best_params_}")

def print_metrics(name, y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} - RMSE: {rmse:.4f}, R2: {r2:.4f}")

print_metrics("Random Forest", y_test, rf_pred)
print_metrics("Gradient Boosting", y_test, gbr_pred)
print_metrics("Extra Trees", y_test, etr_pred)
print_metrics("Elastic Net", y_test, enet_pred)

estimators = [
    ('rf', rf_best),
    ('gbr', gbr_best),
    ('etr', etr_best),
    ('enet', enet_best)
]

voting_regressor = VotingRegressor(
    estimators=estimators,
    n_jobs=-1
)

voting_regressor.fit(X_train_scaled, y_train)
vote_pred = voting_regressor.predict(X_test_scaled)
print_metrics("Voting Regressor", y_test, vote_pred)


# In[39]:


plt.figure(figsize=(10, 7))
plt.scatter(y_test, rf_pred, alpha=0.5, label='Random Forest')
plt.scatter(y_test, gbr_pred, alpha=0.5, label='Gradient Boosting')
plt.scatter(y_test, etr_pred, alpha=0.5, label='Extra Trees')
plt.scatter(y_test, enet_pred, alpha=0.5, label='Elastic Net')
plt.scatter(y_test, vote_pred, alpha=0.7, label='Voting Regressor', marker='X', color='black')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual Engagement Score')
plt.ylabel('Predicted Engagement Score')
plt.title('Actual vs Predicted Engagement Score')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

importances_rf = pd.Series(rf_best.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
importances_rf.plot(kind='barh', color='steelblue')
plt.title('Random Forest Feature Importances')
plt.xlabel('Importance')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

importances_gbr = pd.Series(gbr_best.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
importances_gbr.plot(kind='barh', color='seagreen')
plt.title('Gradient Boosting Feature Importances')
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


# In[ ]:





# In[ ]:


#Other Techniques Tried


# In[ ]:





# In[9]:


from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np

df['Like_Rate'] = df['Likes'] / df['Views'].replace(0, 1)
df['Share_Rate'] = df['Shares'] / df['Views'].replace(0, 1)
df['Comment_Rate'] = df['Comments'] / df['Views'].replace(0, 1)

df['Log_Views'] = np.log1p(df['Views'])
df['Log_Likes'] = np.log1p(df['Likes'])
df['Log_Shares'] = np.log1p(df['Shares'])
df['Log_Comments'] = np.log1p(df['Comments'])

num_cols_extended = [
    'Views', 'Likes', 'Shares', 'Comments', 'Price (USD)',
    'Like_Rate', 'Share_Rate', 'Comment_Rate',
    'Log_Views', 'Log_Likes', 'Log_Shares', 'Log_Comments'
]

cat_cols = ['Platform', 'Style', 'Creator_Type']
df_encoded = pd.get_dummies(df, columns=cat_cols)

X = pd.concat([
    df[num_cols_extended],
    df_encoded.drop(columns=num_cols_extended + ['Engagement_Score', 'Artwork_ID'], errors='ignore')
], axis=1)

y = df['Engagement_Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred = lr.predict(X_test_scaled)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)

print(f"Linear Regression - RMSE: {rmse:.4f}, R2: {r2:.4f}")


# In[46]:


print(df['Engagement_Score'].describe())


# In[60]:


import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

threshold = df['Engagement_Score'].median()
df['Engagement_Level'] = df['Engagement_Score'].apply(lambda x: 'High' if x >= threshold else 'Low')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rfc = RandomForestClassifier(random_state=42, class_weight='balanced')
params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
grid_rf = GridSearchCV(rfc, params, cv=3, scoring='accuracy', n_jobs=-1, verbose=2)
grid_rf.fit(X_train_scaled, y_train)
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test_scaled)
print("Best Parameters:", grid.best_params_)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:\n", accuracy_score(y_test, y_pred))

sns.countplot(x='Engagement_Level', data=df)
plt.title('Class Distribution')
plt.show()


# In[56]:


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

X_num = df[num_cols] 
df_encoded = pd.get_dummies(df[cat_cols])  
X = pd.concat([X_num, df_encoded], axis=1)
y = df['Engagement_Level']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(class_weight='balanced', solver='liblinear', random_state=42)

param_grid = {
    'C': [0.01, 0.1, 1], 
    'penalty': ['l1', 'l2']    
}

grid_search = GridSearchCV(lr, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

best_lr = grid_search.best_estimator_
y_pred = best_lr.predict(X_test_scaled)

print("Best Parameters:", grid_search.best_params_)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:\n", accuracy_score(y_test, y_pred))


# In[58]:


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

X_num = df[num_cols]
df_encoded = pd.get_dummies(df[cat_cols])
X = pd.concat([X_num, df_encoded], axis=1)
y = df['Engagement_Level']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(class_weight='balanced', solver='saga', max_iter=5000, random_state=42)

param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l1', 'l2']
}

grid_search = GridSearchCV(lr, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=2)
grid_search.fit(X_train_scaled, y_train)

best_lr = grid_search.best_estimator_
y_pred = best_lr.predict(X_test_scaled)

print("Best Parameters:", grid_search.best_params_)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:\n", accuracy_score(y_test, y_pred))


# In[64]:


print(df['Views'].describe())
print(df['Likes'].describe())
print(df['Shares'].describe())
print(df['Comments'].describe())
print(df['Price (USD)'].describe())


# In[15]:


#View Regressor
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

num_cols = ['Views', 'Likes', 'Shares', 'Comments', 'Price (USD)', 'Engagement_Score']
X = df[num_cols].drop(columns=['Views']+['Engagement_Score'])

y = np.log1p(df['Views'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rf = RandomForestRegressor(random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_log = rf.predict(X_test_scaled)

y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(y_pred_log)

rmse = mean_squared_error(y_test_orig, y_pred_orig, squared=False)
r2 = r2_score(y_test_orig, y_pred_orig)

print(f"RMSE: {rmse:.2f}")
print(f"R2 score: {r2:.4f}")


# In[41]:


#Likes Regressor
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

num_cols = ['Views', 'Likes', 'Shares', 'Comments', 'Price (USD)', 'Engagement_Score']
X = df[num_cols].drop(columns=['Likes']+['Engagement_Score'])

y = np.log1p(df['Likes'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rf = RandomForestRegressor(random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_log = rf.predict(X_test_scaled)

y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(y_pred_log)

rmse = mean_squared_error(y_test_orig, y_pred_orig, squared=False)
r2 = r2_score(y_test_orig, y_pred_orig)

print(f"RMSE: {rmse:.2f}")
print(f"R2 score: {r2:.4f}")


# In[ ]:




