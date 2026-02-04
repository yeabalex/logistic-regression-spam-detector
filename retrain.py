import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

def retrain_and_evaluate(data_dir='augmented_data'):
    print(f"\n[RETRAIN SCRIPT] Loading data from {data_dir}...")
    try:
        X_train = joblib.load(os.path.join(data_dir, 'X_train_features.pkl'))
        X_test = joblib.load(os.path.join(data_dir, 'X_test_features.pkl'))
        Y_train = joblib.load(os.path.join(data_dir, 'Y_train.pkl'))
        Y_test = joblib.load(os.path.join(data_dir, 'Y_test.pkl'))
    except FileNotFoundError:
        print("Augmented data not found!")
        return

    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    # Train Logistic Regression
    print("\nTraining Logistic Regression on Augmented Data...")
    lr_model = LogisticRegression(random_state=3, max_iter=1000)
    lr_model.fit(X_train, Y_train)
    
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(Y_test, lr_pred)
    print(f"Logistic Regression Test Accuracy: {lr_acc:.4f}")
    print(classification_report(Y_test, lr_pred, target_names=['Spam (0)', 'Ham (1)']))

    # Train Decision Tree
    print("\nTraining Decision Tree on Augmented Data...")
    dt_model = DecisionTreeClassifier(random_state=3)
    dt_model.fit(X_train, Y_train)
    
    dt_pred = dt_model.predict(X_test)
    dt_acc = accuracy_score(Y_test, dt_pred)
    print(f"Decision Tree Test Accuracy: {dt_acc:.4f}")
    print(classification_report(Y_test, dt_pred, target_names=['Spam (0)', 'Ham (1)']))

    # Save best model
    output_model_path = os.path.join(data_dir, 'best_model.pkl')
    if lr_acc > dt_acc:
        joblib.dump(lr_model, output_model_path)
        print(f"Saved Logistic Regression as best model to {output_model_path}")
    else:
        joblib.dump(dt_model, output_model_path)
        print(f"Saved Decision Tree as best model to {output_model_path}")

if __name__ == "__main__":
    retrain_and_evaluate()
