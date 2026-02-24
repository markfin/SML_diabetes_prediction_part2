import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os
import mlflow
import mlflow.sklearn

if __name__ == '__main__':
    # Define the path to the processed dataset
    processed_data_path = os.path.join('data', 'processed', 'diabetes_processed.csv')

    print(f"Loading processed dataset from: {processed_data_path}")
    try:
        # Load the diabetes_processed.csv dataset
        df_processed = pd.read_csv(processed_data_path)
        print("Processed dataset loaded successfully.")

        # Separate features (X) from the target variable (y)
        X = df_processed.drop('Outcome', axis=1)
        y = df_processed['Outcome']
        print("Features (X) and target (y) separated.")

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print("Data split into training and testing sets.")

        # Print the shapes of the resulting sets
        print(f"\nX_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"y_test shape: {y_test.shape}")

        print("\nStarting MLflow experiment tracking...")
        with mlflow.start_run():
            print("MLflow run started.")

            # Define model parameters
            random_state = 42
            solver = 'liblinear'
            model_params = {
                'random_state': random_state,
                'solver': solver
            }

            # Log model parameters
            mlflow.log_params(model_params)
            print(f"Logged model parameters: {model_params}")

            # Train a Logistic Regression model
            print("Training Logistic Regression model...")
            model = LogisticRegression(**model_params)
            model.fit(X_train, y_train)
            print("Logistic Regression model trained.")

            # Make predictions
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            # Calculate evaluation metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_proba)

            # Log metrics
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("roc_auc_score", roc_auc)
            print("Logged evaluation metrics.")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  ROC AUC Score: {roc_auc:.4f}")

            # Log the model
            mlflow.sklearn.log_model(model, "logistic_regression_model")
            print("Logged trained model as artifact: 'logistic_regression_model'")

            print("MLflow run finished successfully.")

    except FileNotFoundError:
        print(f"Error: The file '{processed_data_path}' was not found. Please ensure it exists in the 'data/processed' directory.")
    except Exception as e:
        print(f"An error occurred: {e}")
