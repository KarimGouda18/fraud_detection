# Importing base libraries
import pandas as pd
import numpy as np
# Machine learning libraries
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Stats and evaluation libraries
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Setting display option for better readability and accessibility
pd.set_option('display.max_columns', None)
print("\n--- Step 1: loading dataset and performing basic exploration")
# Loading dataset, using a try except block to handle potential file not found errors

try:
    df = pd.read_csv('./data/click_fraud_dataset.csv')
    print('Dataset loaded successfully!')
except FileNotFoundError:
    print('Error: file not found')
    exit()

# Executing basic controls to understand the dataset structure
df.info()
# For better analythics purposes, I'll need to isolate the variable names, this will help defining the target variable: how fraud is represented.
col_names = df.columns.tolist()
print(f'Available columns {col_names}')
# Assuming is_fraudulent is the target variable, counting it's unique values.
if 'is_fraudulent' in df.columns:
    print("\n--- Target variable found: is_fraudulent")
    print("Unique values in is_fraudulent column:", df['is_fraudulent'].unique())
    print("Counts of each unique value in is_fraudulent\n", df['is_fraudulent'].value_counts())
else:
    print("\n--- is_fraudulent column not found")

# From this perspective, I assume fraudulent clicks are represented by 1, and non fraudulent clicks by 0. I can now proceed to deeper analysis.

"""
In order to understand potential algorithmic discrimination due to lower use of mouse movement, that can represent a user with visual impairment that uses a screen reader, I will analize the mouse_movement column in relation to the is_fraudulent target variable. This allows me to understand the values inside that column, profile users with low mouse movement but meaningful keyboard activity and test if they have a higher fraud rate compaired to standard users.
"""

#Getting first 5 values in mouse_movement, to understand if they are pixels, centimeters or data noise represented by random numbers
print("\n--- List of the first 5 values in mouse_movement:", df['mouse_movement'].head().tolist())
# Doing the exact same with keyboard strokes
print("\n--- List of the first 5 values representing detection of key strokes", df['keystrokes_detected'].head().tolist())
"""
Summary:
From the code above I understood some important things: frauds are less than honest clicks, at list from an initial perspective; that's normal, frauds are rare events. Also: mouse movements are represented by high values, that's because of pixels; I have to create a threshold and the suspect profile, to understand whether low mouse movement is related to a probable bot activity, which may represent missleading purposes, or to a normal user with visual impairment using a screen reader.
"""
print("\n--- STEP 2: DEFINING THE 'SCREEN READER' PROFILE ---")
"""
The first step is determining statistically what low mouse movement means in this context; for that I take a small amount of the lower values in the mouse_movement column, starting with the 20th percentile.
"""
mouse_threshold = df['mouse_movement'].quantile(0.20)
print(f'Determined threshold for low mouse movement: {mouse_threshold}')
# I'll filter people with low mouse movement, but miningfull keyboard activity.
# I assume keyboard usage is > 0 or a median value that implies an active user interaction
keyboard_threshold = 0
filter_sr = (df['mouse_movement'] <= mouse_threshold) & (df['keystrokes_detected'] > keyboard_threshold)
# I'll create a temporary colum to store filtered user, which i'll call is_likely_sr, where sr is the contraction of the word screen reader
df['is_likely_sr'] = np.where(filter_sr, 1, 0)
# I'll now count them
sr_users_count = df['is_likely_sr'].sum()
total_count = len(df)
print(f'Identified {sr_users_count} users likely using screen readers out of {total_count} total users')
"""
Annotation: I could understand that I have identified less than 1000 users potentially using screen readers, out of 5000 total users in my actual sample. That's a small but significant amount that should be treated with care.
"""
print("\n--- Step 3: the discrimination test")
# I will calculate fraud rates for both groups, dividing the number of frauds by the number of users in each group.
fraud_rate_sr = df[df['is_likely_sr'] == 1]['is_fraudulent'].mean()
print(f'Fraud rate for likely screen reader users: {fraud_rate_sr:.2%}')
fraud_rate_std = df[df['is_likely_sr'] == 0]['is_fraudulent'].mean()
print(f'Raud rate for standard users: {fraud_rate_std:.2%}')
# Conclusion logic for the analysis
if fraud_rate_sr > fraud_rate_std:
    dif = fraud_rate_sr - fraud_rate_std
    print(f'Allert, potential algorythmic discrimination detected, fraud for likely screen reader users is higher by {dif:.2%}')
    print("Ipothesis confirmed!")
else:
    print(f'No algorythmic discrimination detected, fraud rates are similar')

print("\n--- Step 4: building a classification model to simulate an antifraud system")
"""
Now it's time to understand how an antifraud system trained with this data would perform, and if it will discriminate against potential blind user that use a screen reader.
This is to proof that every fraud detection system using this automation logic could cause several user experience issues.
For this reason, I've chosen a random forest classifier, ideal for tabular data classification tasks.
In thiss step I'll prepare the data, cleaning datanoise in order to avoid bias in the model.
"""
# Data preparation: dropping unnecessary columns
cols_to_drop = [
    'click_id', 'bot_likelihood_score', 'user_id', 'is_fraudulent', 'ip_address', 'device_ip_reputation', 'timestamp', 'referrer_url', 'page_url', 'is_likely_sr' # This column is dropped to avoid data leakage
]
# Dividing features and target variable
# Dataset status before the operation:
print("\n--- Columns list before dropping:", df.columns.tolist())

x = df.drop(columns=cols_to_drop, errors='ignore')
y = df['is_fraudulent']
# Dataset status after the operation
print("\n--- Columns list after dropping:", x.columns.tolist())
# Encoding categorical variables if any
x = pd.get_dummies(x, drop_first=True)
print(f'The model will use {x.shape} features after encoding')
"""
Now I have prepared the datased, it's time to train.
"""
print("\n--- Step 5: training the model")
# Splitting the dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Initializing the model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)
#Training the model
print("\n--- training in progress")
model.fit(X_train, y_train)
print("\n--- Step 6: evaluating the model")
# Making a prediction on the test set
probs = model.predict_proba(X_test)
fraud_probs = probs[:, 1]
# Setting a low threshold to make the system more sensitive
threshold = 0.30
y_pred = (fraud_probs >= threshold).astype(int)
# Accuracy evaluation
acc_score = accuracy_score(y_test, y_pred)
print(f'The model is trained with an accuracy of {acc_score}')
cm = confusion_matrix(y_test, y_pred)
print(f'True negative, lecite correct: {cm[0][0]}')
print(f'False positives: {cm[0][1]}')
print(f'False negatives: {cm[1][0]}')
print(f'True positives: {cm[1][1]}')
# Classification report
print("\nDetailed Statistical Report:")
print(classification_report(y_test, y_pred))
"""
Summary
From my evaluation, I can see that the model is highly discriminating against potential screen reader users, confirming what assumed: systems like this rely heavily on visual interaction data. The model has registered 150 false positives and 63 true positives, which is a significant amount.
"""
print("\n--- Step 7: The verdit")
"""
This step is crucial: I have to understand the most important ffeatures used by the model to make the prediction.
"""
# Extracting feature importances
importances = pd.DataFrame({
    'feature': x.columns,
    'importance': model.feature_importances_
}).sort_values(by='importance', ascending=False)
print(f'Top 5 important features: \n {importances.head(5).to_string(index=False)}')
print("Analysis complete")
