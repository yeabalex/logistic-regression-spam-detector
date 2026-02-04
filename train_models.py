import joblib
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score

def load_data(data_dir='processed_data'):
    print(f"Loading data from {data_dir}...")
    try:
        X_train_features = joblib.load(os.path.join(data_dir, 'X_train_features.pkl'))
        X_test_features = joblib.load(os.path.join(data_dir, 'X_test_features.pkl'))
        Y_train = joblib.load(os.path.join(data_dir, 'Y_train.pkl'))
        Y_test = joblib.load(os.path.join(data_dir, 'Y_test.pkl'))
        print("Data loaded successfully.")
        return X_train_features, X_test_features, Y_train, Y_test
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return None, None, None, None

def train_logistic_regression(X_train, Y_train, X_test, Y_test):
    print("\n--- Logistic Regression ---")
    model = LogisticRegression(random_state=3)
    
    print("Training Logistic Regression model...")
    model.fit(X_train, Y_train)
    
    print("Making predictions...")
    prediction_on_training_data = model.predict(X_train)
    accuracy_on_training_data = accuracy_score(Y_train, prediction_on_training_data)
    
    prediction_on_test_data = model.predict(X_test)
    accuracy_on_test_data = accuracy_score(Y_test, prediction_on_test_data)
    
    print(f"Accuracy on Training Data: {accuracy_on_training_data:.4f}")
    print(f"Accuracy on Test Data: {accuracy_on_test_data:.4f}")
    
    print("\nClassification Report (Test Data):")
    print(classification_report(Y_test, prediction_on_test_data, target_names=['Spam (0)', 'Ham (1)']))
    
    print("Confusion Matrix:")
    print(confusion_matrix(Y_test, prediction_on_test_data))
    
    precision = precision_score(Y_test, prediction_on_test_data, average='weighted')
    recall = recall_score(Y_test, prediction_on_test_data, average='weighted')
    f1 = f1_score(Y_test, prediction_on_test_data, average='weighted')
    
    print(f"Precision (Weighted): {precision:.4f}")
    print(f"Recall (Weighted): {recall:.4f}")
    print(f"F1-Score (Weighted): {f1:.4f}")
    
    return model

def train_decision_tree(X_train, Y_train, X_test, Y_test):
    print("\n--- Decision Tree ---")
    # Using a max_depth to prevent overfitting, or default
    model = DecisionTreeClassifier(random_state=3)
    
    print("Training Decision Tree model...")
    model.fit(X_train, Y_train)
    
    print("Making predictions...")
    prediction_on_training_data = model.predict(X_train)
    accuracy_on_training_data = accuracy_score(Y_train, prediction_on_training_data)
    
    prediction_on_test_data = model.predict(X_test)
    accuracy_on_test_data = accuracy_score(Y_test, prediction_on_test_data)
    
    print(f"Accuracy on Training Data: {accuracy_on_training_data:.4f}")
    print(f"Accuracy on Test Data: {accuracy_on_test_data:.4f}")

    print("\nClassification Report (Test Data):")
    print(classification_report(Y_test, prediction_on_test_data, target_names=['Spam (0)', 'Ham (1)']))

    print("Confusion Matrix:")
    print(confusion_matrix(Y_test, prediction_on_test_data))

    precision = precision_score(Y_test, prediction_on_test_data, average='weighted')
    recall = recall_score(Y_test, prediction_on_test_data, average='weighted')
    f1 = f1_score(Y_test, prediction_on_test_data, average='weighted')

    print(f"Precision (Weighted): {precision:.4f}")
    print(f"Recall (Weighted): {recall:.4f}")
    print(f"F1-Score (Weighted): {f1:.4f}")

    return model

def main():
    X_train, X_test, Y_train, Y_test = load_data()
    
    if X_train is None:
        return

    # Train Logistic Regression
    lr_model = train_logistic_regression(X_train, Y_train, X_test, Y_test)
    
    # Train Decision Tree
    dt_model = train_decision_tree(X_train, Y_train, X_test, Y_test)
    
    # Save the best model (optional, but good practice usually)
    # joblib.dump(lr_model, 'processed_data/logistic_regression_model.pkl')

if __name__ == "__main__":
    main()
