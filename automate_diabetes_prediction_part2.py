import pandas as pd
import os

def preprocess_diabetes_data(df):
    """
    Replaces '0' values in specified columns (Glucose, BloodPressure, SkinThickness, Insulin, BMI)
    with the median of non-zero values for each respective column.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The DataFrame with '0' values replaced by medians.
    """
    df_processed = df.copy()
    columns_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

    for col in columns_to_impute:
        # Calculate median of non-zero values
        median_val = df_processed[df_processed[col] != 0][col].median()
        # Replace zero values with the calculated median
        df_processed[col] = df_processed[col].replace(0, median_val)
        print(f"Replaced 0s in '{col}' with median: {median_val}")

    return df_processed

if __name__ == '__main__':
    # Define input and output paths
    input_file_path = os.path.join('data', 'raw', 'diabetes_prediction_dataset.csv')
    output_file_path = os.path.join('data', 'processed', 'diabetes_processed.csv')

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    print(f"Loading dataset from: {input_file_path}")
    try:
        df = pd.read_csv(input_file_path)
        print("Dataset loaded successfully.")

        print("Starting preprocessing...")
        df_processed = preprocess_diabetes_data(df)
        print("Preprocessing complete.")

        print(f"Saving processed dataset to: {output_file_path}")
        df_processed.to_csv(output_file_path, index=False)
        print("Processed dataset saved successfully.")

        print("\nFirst 5 rows of the processed DataFrame:")
        print(df_processed.head())
        print("\nInfo of the processed DataFrame:")
        df_processed.info()

    except FileNotFoundError:
        print(f"Error: The file '{input_file_path}' was not found. Please ensure it exists in the 'data/raw' directory.")
    except Exception as e:
        print(f"An error occurred: {e}")
