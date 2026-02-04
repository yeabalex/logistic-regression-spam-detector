import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import traceback
import sys

def preprocess():
    try:
        # 1. Load Data
        print("Loading data...", flush=True)
        df = pd.read_csv('mail_data.csv')
        print(f"Initial Data Shape: {df.shape}", flush=True)
        
        # 2. Data Cleaning
        print("Checking nulls...", flush=True)
        # Check for null values
        print(df.isnull().sum(), flush=True)

        # Replace null values with empty string
        data = df.fillna('')
        
        print("Forcing Message to string...", flush=True)
        # Ensure Message column is string
        data['Message'] = data['Message'].astype(str)

        # 3. Label Encoding
        print("Encoding labels...", flush=True)
        # Map spam to 0 and ham to 1
        data['Category'] = data['Category'].map({'spam': 0, 'ham': 1})
        
        # Check if any NaN after mapping
        if data['Category'].isnull().any():
            print("Warning: Some categories were not 'spam' or 'ham'.", flush=True)
            print(data[data['Category'].isnull()], flush=True)
            # Drop them? Or fill?
            data = data.dropna(subset=['Category'])

        print("Label Distribution:", flush=True)
        print(data['Category'].value_counts(), flush=True)

        X = data['Message']
        Y = data['Category']

        # 4. Train-Test Split
        print("Splitting data...", flush=True)
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=3)

        print(f"X_train shape: {X_train.shape}", flush=True)
        
        # 5. Feature Extraction
        print("Vectorizing...", flush=True)
        feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)

        X_train_features = feature_extraction.fit_transform(X_train)
        X_test_features = feature_extraction.transform(X_test)

        # Convert Y_train and Y_test to integers type
        Y_train = Y_train.astype(int)
        Y_test = Y_test.astype(int)

        print(f"X_train_features shape: {X_train_features.shape}", flush=True)
        print(f"X_test_features shape: {X_test_features.shape}", flush=True)

        # 6. Save Arrays and Vectorizer
        import joblib
        import os
        
        output_dir = 'processed_data'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        print(f"Saving artifacts to {output_dir}...", flush=True)
        joblib.dump(feature_extraction, os.path.join(output_dir, 'vectorizer.pkl'))
        joblib.dump(X_train_features, os.path.join(output_dir, 'X_train_features.pkl'))
        joblib.dump(X_test_features, os.path.join(output_dir, 'X_test_features.pkl'))
        joblib.dump(Y_train, os.path.join(output_dir, 'Y_train.pkl'))
        joblib.dump(Y_test, os.path.join(output_dir, 'Y_test.pkl'))

        print("Preprocessing complete.", flush=True)
        
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    preprocess()
