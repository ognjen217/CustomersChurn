from sklearn.feature_selection import RFE
import csv
import re
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE, RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.base import BaseEstimator, ClassifierMixin

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter


def read_csv_to_dict(filename):
    data_dict = {}
    with open(filename, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            customer_id = row['CustomerId']
            other_values = [
                row['Surname'],
                row['CreditScore'],
                row['Geography'],
                row['Gender'],
                row['Age'],
                row['Tenure'],
                row['Balance'],
                row['NumOfProducts'],
                row['HasCrCard'],
                row['IsActiveMember'],
                row['EstimatedSalary'],
                row['Exited'],
                row['Complain'],
                row['Satisfaction Score'],
                row['Card Type'],
                row['Point Earned']
            ]
            data_dict[customer_id] = other_values
    return data_dict


def filter_by_surname(data_dict):
    filtered_dict = {}
    saved = 0
    for customer_id, other_values in data_dict.items():
        surname = other_values[0]
        if re.match(r'^[a-zA-Z0-9\' ]+$', surname):
            filtered_dict[customer_id] = other_values
            saved += 1
    print("Saved data count: ", saved)
    return filtered_dict


def count_customers_left(filtered_dict):
    count = 0
    for values in filtered_dict.values():
        if values[-5] == '1':
            count += 1
    print(f"Number of customers who left the bank: {count}")
    return count


def dict_to_csv(data_dict, output_filename):
    if not data_dict:
        raise ValueError("The input dictionary is empty")

    column_names = ['CustomerId', 'Surname', 'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
                    'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited', 'Complain', 'Satisfaction Score', 'Card Type', 'Point Earned']

    with open(output_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(column_names)
        for customer_id, values in data_dict.items():
            writer.writerow([customer_id] + values)


def exploratory_data_analysis_num_vals(df):
    # Prikaz korelacije atributa
    correlation_matrix = df.corr()
    plt.figure(figsize=(15, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Korelacija između atributa', fontsize=18)
    plt.show()

    # Raspodela ciljnog atributa
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Exited')
    plt.title('Raspodela ciljnog atributa (Exited)', fontsize=18)
    plt.show()

    # Distribucija numeričkih atributa u odnosu na ciljni atribut
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
                'EstimatedSalary', 'Satisfaction Score', 'Points Earned']

    num_cols_count = len(num_cols)
    num_rows = num_cols_count // 3 + (1 if num_cols_count % 3 != 0 else 0)
    num_cols_per_row = min(num_cols_count, 3)

    fig, axes = plt.subplots(num_rows, num_cols_per_row,
                             figsize=(15, 5 * num_rows))
    fig.suptitle('Distribucija numeričkih atributa u odnosu na Exited',
                 fontsize=22, y=1.7)  # Adjust spacing

    if num_cols_count % 3 != 0:
        for ax in axes[-1, num_cols_count % 3:]:
            ax.set_axis_off()  # Hide unused subplots

    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        if col in df.columns:
            ax = axes[i]
            sns.histplot(data=df, x=col, hue='Exited',
                         kde=True, element='step', ax=ax)
            ax.set_title(f'{col} ', fontsize=14)
            ax.tick_params(axis='both', which='major',
                           labelsize=12)  # Adjust label size

            handles, labels = ax.get_legend_handles_labels()
            if handles and labels:  # Check if there are handles and labels
                ax.legend(handles, labels, title='Exited',
                          fontsize=12)  # Add legend

    plt.tight_layout()  # Adjust the subplots for better layout
    plt.show()


def identify_significant_features(data):
    X = data.drop(columns=['Exited'])
    y = data['Exited']

    X = pd.get_dummies(X, drop_first=False)
    X = X.values
    y = y.values

    # Use RandomForestClassifier for feature selection
    model = RandomForestClassifier(random_state=42, max_depth=6)
    rfe = RFE(estimator=model, n_features_to_select=1)
    rfe.fit(X, y)

    # Get the ranking of the features
    ranking = rfe.ranking_
    feature_importances = pd.Series(
        1 / ranking, index=data.drop(columns=['Exited']).columns)
    feature_importances = feature_importances / \
        feature_importances.sum() * 100  # Convert to percentages

    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_importances, y=feature_importances.index)
    plt.title('Significance of Features According to RFE')
    plt.xlabel('Percentage Significance')
    plt.ylabel('Features')
    plt.show()

    print("Significance of Features According to RFE (%):\n", feature_importances)

# Example usage:
# identify_significant_features(preprocessed_data)


def input_output(data):
    X = data.drop(columns=['Exited'])
    y = data['Exited']

    return X, y


def preprocess_data(df, columns_to_remove=None):
    # Ensure the input is a DataFrame
    if isinstance(df, dict):
        df = pd.DataFrame(df)

    # Define columns to drop
    columns_to_drop = ['RowNumber', 'CustomerId', 'Surname']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

    # Remove the specified columns if provided
    if columns_to_remove is not None:
        df = df.drop(
            columns=[col for col in columns_to_remove if col in df.columns])

    initial_row_count = len(df)

    # Remove anomalies in EstimatedSalary, Balance, and CreditScore columns using IQR technique
    for col in ['EstimatedSalary', 'Balance', 'CreditScore']:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

    final_row_count = len(df)
    removed_data_percentage = (
        initial_row_count - final_row_count) / initial_row_count * 100
    print(f"Percentage of data removed: {removed_data_percentage:.2f}%")

    # Separate target column 'Exited'
    y = df['Exited']
    X = df.drop(columns=['Exited', 'Complain'])

    # Define numerical and categorical columns
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
                'EstimatedSalary', 'Satisfaction Score', 'Points Earned']
    cat_cols = ['Geography', 'Gender',
                'HasCrCard', 'IsActiveMember', 'Card Type']

    # Remove the specified column from numerical or categorical columns list
    num_cols = [col for col in num_cols if col in X.columns and (
        columns_to_remove is None or col not in columns_to_remove)]
    cat_cols = [col for col in cat_cols if col in X.columns and (
        columns_to_remove is None or col not in columns_to_remove)]

    # Preprocessing pipelines
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    transformers = [('num', num_pipeline, num_cols)]

    if cat_cols:
        cat_pipeline = Pipeline([
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])
        transformers.append(('cat', cat_pipeline, cat_cols))  # type: ignore

    preprocessor = ColumnTransformer(
        transformers=transformers,
        # Allow the rest of the columns to pass through (none in this case)
        remainder='passthrough'
    )

    X_transformed = preprocessor.fit_transform(X)

    if isinstance(X_transformed, np.ndarray):
        X_dense = X_transformed
    else:
        X_dense = np.asarray(X_transformed)

    # Create feature names
    num_feature_names = num_cols
    if cat_cols:
        cat_feature_names = list(preprocessor.named_transformers_[
                                 'cat'].named_steps['encoder'].get_feature_names_out(cat_cols))
    else:
        cat_feature_names = []

    feature_names = num_feature_names + cat_feature_names
    feature_names.append("Exited")
    # Create DataFrame from the transformed data
    df_preprocessed = pd.DataFrame(X_dense, columns=feature_names)

    # Add the target column 'Exited' back to the DataFrame
    df_preprocessed['Exited'] = y.values

    return df_preprocessed


"""def preprocess_data(df):
    # Define columns to drop
    columns_to_drop = ['RowNumber', 'CustomerId', 'Surname']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # Remove anomalies in EstimatedSalary, Balance, and CreditScore columns
    for col in ['EstimatedSalary', 'Balance', 'CreditScore']:
        lower_bound = df[col].quantile(0.02)
        upper_bound = df[col].quantile(0.98)
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    # Separate target column 'Exited'
    y = df['Exited']
    X = df.drop(columns=['Exited', "Complain"])
    
    # Define numerical and categorical columns
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary', 'Satisfaction Score', 'Points Earned']
    cat_cols = ['Geography', 'Gender', 'HasCrCard', 'IsActiveMember', 'Card Type']
    
    num_cols = [col for col in num_cols if col in X.columns]
    cat_cols = [col for col in cat_cols if col in X.columns]
    
    # Preprocessing pipelines
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ('encoder', OneHotEncoder())
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_cols),
            ('cat', cat_pipeline, cat_cols)
        ],
        remainder='passthrough'  # Allow the rest of the columns to pass through (none in this case)
    )
    
    X_transformed = preprocessor.fit_transform(X)
    
    if isinstance(X_transformed, np.ndarray):
        X_dense = X_transformed
    else:
        X_dense = np.asarray(X_transformed)
    
    # Create feature names
    num_feature_names = num_cols
    cat_feature_names = list(preprocessor.named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(cat_cols))
    feature_names = num_feature_names + cat_feature_names 
    feature_names.append('Exited')
    
    '''
    # Output information for debugging
    print("Shape of transformed data:", X_dense)
    print("Number of numerical feature names:", len(num_feature_names))
    print("Number of categorical feature names:", len(cat_feature_names))
    print("Total number of feature names:", len(feature_names))
    print("Feature names:", feature_names)
    '''

    # Create DataFrame from the transformed data
    df_preprocessed = pd.DataFrame(X_dense, columns=feature_names)
    
    # Add the target column 'Exited' back to the DataFrame
    df_preprocessed['Exited'] = y.values
    

    return df_preprocessed
"""
