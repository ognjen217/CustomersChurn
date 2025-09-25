import pandas as pd
import data_analysis
import data_balancing
import model_testing as mt
from sklearn.model_selection import train_test_split
# import custom_KNN

# type: ignore # type: ignore # type: ignore
data = data_analysis.read_csv_to_dict('Customer-Churn-Records.csv')
data = data_analysis.filter_by_surname(data)
customersWhoHaveLeft = data_analysis.count_customers_left(data)
data_analysis.dict_to_csv(data, 'Customer-Churn-Records_Filtered.csv')

# Pretpostavljamo da su podaci u CSV formatu
filename = 'Customer-Churn-Records_Filtered.csv'
data = pd.read_csv(filename)

# Preprocesiranje podataka
# ["Geography", "Gender", "HasCrCard", "Card Type", "IsActiveMember"]
col_to_remove = None
preprocessed_data = data_analysis.preprocess_data(
    data, columns_to_remove=col_to_remove)

# Eksplorativna analiza podataka
# data_analysis.exploratory_data_analysis_num_vals(preprocessed_data)

# Identifikacija značajnih atributa
X, y = preprocessed_data.drop('Exited', axis=1), preprocessed_data['Exited']
# data_balancing.write_data_to_csv(X, y, "nesto moje.csv")

# data_analysis.identify_significant_features(preprocessed_data)

X, y = preprocessed_data.drop('Exited', axis=1), preprocessed_data['Exited']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

X_train, y_train = data_balancing.balance_dataset(X_train, y_train)
X_test, y_test = data_balancing.balance_dataset(X_test, y_test)

data_balancing.write_data_to_csv(
    X_train, y_train, "resampled_balanced_dataset_cutted_train.csv")
data_balancing.write_data_to_csv(
    X_test, y_test, "resampled_balanced_dataset_cutted_test.csv")

mt.ensemble_classification(X_train, X_test, y_train, y_test)


"""
print(X_test, y_test)
#elbow test
custom_KNN.elbow_method(X_train, y_train, max_k=10)
k = int(input("Unesite K za KNN: "))

# Treniranje KNN modela
knn = custom_KNN.KNN(k=3)
knn.fit(X_train, y_train)
predictions = knn.predict(X_test)

custom_KNN.evaluate_model(predictions, y_test)"""
