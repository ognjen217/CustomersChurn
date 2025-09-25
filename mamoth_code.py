import csv
import re
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_predict, GridSearchCV
from sklearn.ensemble import StackingClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import pandas as pd
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from data_analysis import input_output as io


def balance_dataset(data, method='both', ratio=None):
    X, y = io(data)
    """
    Balance the dataset using oversampling, undersampling, or both.
    
    Parameters:
        X (DataFrame): Features dataframe.
        y (Series): Target variable.
        method (str): Method for balancing the dataset. Possible values: 'over', 'under', 'both'.
        ratio (float or dict): Ratio of minority class over majority class for resampling.
            If 'auto', set ratio to be inverse of original class frequencies.
    
    Returns:
        X_resampled (DataFrame): Resampled features.
        y_resampled (Series): Resampled target variable.
    """
    if method == 'over':
        oversampler = RandomOverSampler(sampling_strategy=str(ratio))
        X_resampled, y_resampled = oversampler.fit_resample(X, y) # type: ignore
    elif method == 'under':
        undersampler = RandomUnderSampler(sampling_strategy=str(ratio))
        X_resampled, y_resampled = undersampler.fit_resample(X, y) # type: ignore
    elif method == 'both':
        oversampler = RandomOverSampler(sampling_strategy=str(ratio))
        X_resampled, y_resampled = oversampler.fit_resample(X, y) # type: ignore
        undersampler = RandomUnderSampler(sampling_strategy='auto')
        X_resampled, y_resampled = undersampler.fit_resample(X_resampled, y_resampled) # type: ignore
    else:
            raise ValueError("Invalid method. Choose from 'over', 'under', or 'both'.")

    return X_resampled, y_resampled

import pandas as pd

def write_data_to_csv(X, y, filename):
    """
    Write feature matrix X, target variable y, and column names to a CSV file.

    Parameters:
        X (DataFrame): Features dataframe.
        y (Series): Target variable.
        filename (str): Name of the CSV file to write.

    Returns:
        None
    """
    # Merge X and y into a single DataFrame
    df = pd.concat([X, y], axis=1)

    # Write the DataFrame to a CSV file
    df.to_csv(filename, index=False)

    print(f"Data has been written to {filename}")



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
    
    column_names = ['CustomerId', 'Surname', 'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited', 'Complain', 'Satisfaction Score', 'Card Type', 'Point Earned']
    
    with open(output_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(column_names)
        for customer_id, values in data_dict.items():
            writer.writerow([customer_id] + values)
            
"""
def preprocess_data(df):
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
def exploratory_data_analysis_num_vals(df):
    # Prikaz korelacije atributa
    correlation_matrix = df.corr()
    plt.figure(figsize=(15, 10))
    sns.heatmap(correlation_matrix, annot=True, f='.2f', cmap='coolwarm')
    plt.title('Korelacija između atributa', fontsize=18)
    plt.show()

    # Raspodela ciljnog atributa
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Exited')
    plt.title('Raspodela ciljnog atributa (Exited)', fontsize=18)
    plt.show()

    # Distribucija numeričkih atributa u odnosu na ciljni atribut
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary', 'Satisfaction Score', 'Points Earned']
    
    num_cols_count = len(num_cols)
    num_rows = num_cols_count // 3 + (1 if num_cols_count % 3 != 0 else 0)
    num_cols_per_row = min(num_cols_count, 3)
    
    fig, axes = plt.subplots(num_rows, num_cols_per_row, figsize=(15, 5 * num_rows))
    fig.suptitle('Distribucija numeričkih atributa u odnosu na Exited', fontsize=22, y=1.7)  # Adjust spacing
    
    if num_cols_count % 3 != 0:
        for ax in axes[-1, num_cols_count % 3:]:
            ax.set_axis_off()  # Hide unused subplots
    
    axes = axes.flatten()
    
    for i, col in enumerate(num_cols):
        if col in df.columns:
            ax = axes[i]
            sns.histplot(data=df, x=col, hue='Exited', kde=True, element='step', ax=ax)
            ax.set_title(f'{col} ', fontsize=14)
            ax.tick_params(axis='both', which='major', labelsize=12)  # Adjust label size
            
            handles, labels = ax.get_legend_handles_labels()
            if handles and labels:  # Check if there are handles and labels
                ax.legend(handles, labels, title='Exited', fontsize=12)  # Add legend
            
    plt.tight_layout()  # Adjust the subplots for better layout
    plt.show()

def identify_significant_features(data):
    X = data.drop(columns=['Exited'])
    y = data['Exited']

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    feature_importances = pd.Series(model.feature_importances_, index=X.columns)
    feature_importances = feature_importances.sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_importances, y=feature_importances.index)
    plt.title('Znacajnost atributa')
    plt.show()

    print("Znacajnost atributa:\n", feature_importances)

def input_output(data):
    X = data.drop(columns=['Exited'])
    y = data['Exited']
    
    return X, y

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def preprocess_data(df, columns_to_remove=None):
    # Ensure the input is a DataFrame
    if isinstance(df, dict):
        df = pd.DataFrame(df)
    
    # Define columns to drop
    columns_to_drop = ['RowNumber', 'CustomerId', 'Surname']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # Remove the specified columns if provided
    if columns_to_remove is not None:
        df = df.drop(columns=[col for col in columns_to_remove if col in df.columns])
    
    # Remove anomalies in EstimatedSalary, Balance, and CreditScore columns
    for col in ['EstimatedSalary', 'Balance', 'CreditScore']:
        if col in df.columns:
            lower_bound = df[col].quantile(0.02)
            upper_bound = df[col].quantile(0.98)
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    # Separate target column 'Exited'
    y = df['Exited']
    X = df.drop(columns=['Exited', 'Complain'])
    
    # Define numerical and categorical columns
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary', 'Satisfaction Score', 'Points Earned']
    cat_cols = ['Geography', 'Gender', 'HasCrCard', 'IsActiveMember', 'Card Type']
    
    # Remove the specified column from numerical or categorical columns list
    num_cols = [col for col in num_cols if col in X.columns and (columns_to_remove is None or col not in columns_to_remove)]
    cat_cols = [col for col in cat_cols if col in X.columns and (columns_to_remove is None or col not in columns_to_remove)]
    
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
        transformers.append(('cat', cat_pipeline, cat_cols)) # type: ignore
        
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder='passthrough'  # Allow the rest of the columns to pass through (none in this case)
    )
    
    X_transformed = preprocessor.fit_transform(X)
    
    if isinstance(X_transformed, np.ndarray):
        X_dense = X_transformed
    else:
        X_dense = np.asarray(X_transformed)
    
    # Create feature names
    num_feature_names = num_cols
    if cat_cols:
        cat_feature_names = list(preprocessor.named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(cat_cols))
    else:
        cat_feature_names = []
        
    feature_names = num_feature_names + cat_feature_names
    feature_names.append("Exited")
    # Create DataFrame from the transformed data
    df_preprocessed = pd.DataFrame(X_dense, columns=feature_names)
    
    # Add the target column 'Exited' back to the DataFrame
    df_preprocessed['Exited'] = y.values
    
    return df_preprocessed

def ensemble_classification(data):
    X, y = data.drop('Exited', axis=1), data['Exited']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Definisanje osnovnih klasifikatora za stacking
    base_models = [
        ('decision_tree', DecisionTreeClassifier(max_depth=6)),
        ('svm', SVC(kernel='linear', probability=True))
    ]

    # Definisanje modela
    stacking_model = StackingClassifier(estimators=base_models, final_estimator=DecisionTreeClassifier())
    bagging_model = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=20, random_state=42)
    boosting_model = AdaBoostClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, learning_rate=0.1, algorithm='SAMME', random_state=42)

    models = [stacking_model, bagging_model, boosting_model]
    model_names = ['Stacking', 'Bagging', 'Boosting']
    
    # Hiperparametri za Grid Search
    param_grid_stacking = {
        'final_estimator__max_depth': [None, 10, 20],
        'final_estimator__min_samples_split': [2, 5, 10]
    }
    param_grid_bagging = {
        'n_estimators': [10, 20, 30],
        'max_samples': [0.5, 0.75, 1.0],
        'estimator__max_depth': [None, 10, 20]
    }
    param_grid_boosting = {
        'n_estimators': [30, 50, 70],
        'learning_rate': [0.01, 0.1, 0.5],
        'estimator__max_depth': [None, 10, 20]
    }

    param_grids = [param_grid_stacking, param_grid_bagging, param_grid_boosting]
    
    best_models = []

    for model, param_grid, name in zip(models, param_grids, model_names):
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=2)
        grid_search.fit(X_train, y_train)
        best_models.append(grid_search.best_estimator_)
        print(f"Najbolji parametri za {name}: {grid_search.best_params_}")

    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for i, (model, name) in enumerate(zip(best_models, model_names)):
        y_pred = cross_val_predict(model, X, y, cv=5, method='predict_proba')[:, 1]
        y_pred_class = (y_pred > 0.5).astype(int)
        
        accuracy = accuracy_score(y, y_pred_class)
        precision = precision_score(y, y_pred_class)
        recall = recall_score(y, y_pred_class)
        f1 = f1_score(y, y_pred_class)
        
        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        
        print(f"\nIzveštaj o klasifikaciji za {name}:\n", classification_report(y, y_pred_class))
        conf_matrix = confusion_matrix(y, y_pred_class)
        print(f"Matrica konfuzije za {name}:\n", conf_matrix)

        sns.heatmap(conf_matrix, annot=True, f='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'Matrica konfuzije za {name}')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')

    plt.tight_layout()
    plt.show()

    # Plot accuracy
    plt.figure(figsize=(8, 6))
    plt.bar(model_names, accuracies, color='skyblue')
    plt.title('Accuracy of Models')
    plt.xlabel('Model')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.2)
    plt.show()

    # Plot other metrics
    plt.figure(figsize=(10, 6))
    plt.plot(model_names, precisions, marker='o', label='Precision', color='blue')
    plt.plot(model_names, recalls, marker='o', label='Recall', color='green')
    plt.plot(model_names, f1_scores, marker='o', label='F1 Score', color='orange')
    plt.title('Precision, Recall, and F1 Score of Models')
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.ylim(0, 1.2)
    plt.legend()
    plt.grid(True)
    plt.show()

data = read_csv_to_dict('Customer-Churn-Records.csv') # type: ignore # type: ignore # type: ignore
data = filter_by_surname(data)
customersWhoHaveLeft = count_customers_left(data)
dict_to_csv(data, 'Customer-Churn-Records_Filtered.csv')


'''
for customer in data.keys():
    print(data[customer], "\n")

'''

filename = 'Customer-Churn-Records_Filtered.csv'  # Pretpostavljamo da su podaci u CSV formatu
data = pd.read_csv(filename)

# Preprocesiranje podataka 
col_to_remove = [ "Gender", "HasCrCard", "Card Type"]
preprocessed_data = preprocess_data(data,columns_to_remove= col_to_remove)

# Eksplorativna analiza podataka
exploratory_data_analysis_num_vals(preprocessed_data)

# Identifikacija značajnih atributa
identify_significant_features(preprocessed_data)

X_resampled, y_resampled = balance_dataset(preprocessed_data, method='both', ratio='auto')

write_data_to_csv(X_resampled, y_resampled, "resampled_balanced_dataset_cutted.csv")

ensemble_classification(data=preprocessed_data)
