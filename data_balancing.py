from imblearn.under_sampling import RandomUnderSampler
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def balance_dataset(X_train, y_train):
    X, y = X_train, y_train
    """
    Balance the dataset by oversampling the minority class to the arithmetic mean
    and undersampling the majority class to the same number of samples.
    
    Parameters:
        X (DataFrame): Features dataframe.
        y (Series): Target variable.
    
    Returns:
        X_resampled (DataFrame): Resampled features.
        y_resampled (Series): Resampled target variable.
    """
    # Count the number of samples for each class
    class_counts = y.value_counts()
    majority_class = class_counts.idxmax()
    minority_class = class_counts.idxmin()
    n_majority = class_counts.max()
    n_minority = class_counts.min()

    # Calculate the target number of samples for balancing
    target_samples = (n_majority + n_minority) // 2

    # Oversample the minority class to the target number of samples
    smote = SMOTE(sampling_strategy={
                  minority_class: target_samples}, random_state=42)  # type: ignore
    X_resampled, y_resampled = smote.fit_resample(X, y)  # type: ignore

    # Undersample the majority class to the target number of samples
    undersampler = RandomUnderSampler(sampling_strategy={
                                      majority_class: target_samples}, random_state=42)  # type: ignore
    X_resampled, y_resampled = undersampler.fit_resample( # type: ignore
        X_resampled, y_resampled)  # type: ignore

    return X_resampled, y_resampled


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
