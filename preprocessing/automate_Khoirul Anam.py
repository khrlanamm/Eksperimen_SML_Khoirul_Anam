import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_data(input_csv_path, output_dir):
    """
    Reads the raw Crop Recommendation CSV, renames features to standard (N, P, K),
    applies StandardScaler to numerical features, applies LabelEncoder to the label target,
    and saves both X_processed.csv and y_processed.csv to the specified output directory.
    """
    print(f"Reading input data from: {input_csv_path}")
    df = pd.read_csv(input_csv_path)
    
    # Rename columns to standard features (N, P, K)
    df = df.rename(columns={
        'Nitrogen': 'N',
        'phosphorus': 'P',
        'potassium': 'K'
    })
    
    # List of numerical features to scale
    numerical_features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Separate features and target label
    X = df[numerical_features]
    y = df['label']
    
    # Apply StandardScaler
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=numerical_features)
    
    # Apply LabelEncoder
    label_encoder = LabelEncoder()
    y_encoded = pd.Series(label_encoder.fit_transform(y), name='label')
    
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the processed dataframes to CSV
    x_output_path = os.path.join(output_dir, 'X_processed.csv')
    y_output_path = os.path.join(output_dir, 'y_processed.csv')
    
    X_scaled.to_csv(x_output_path, index=False)
    y_encoded.to_csv(y_output_path, index=False)
    
    print(f"Data preprocessing successful!")
    print(f"Saved: {x_output_path}")
    print(f"Saved: {y_output_path}")

if __name__ == '__main__':
    # Determine the script's directory to resolve relative paths if executed from elsewhere
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Set relative paths from the script directory
    input_path = os.path.join(script_dir, '../dataset_raw/Crop_recommendation.csv')
    output_path = os.path.join(script_dir, 'dataset_preprocessing')
    
    preprocess_data(input_path, output_path)
