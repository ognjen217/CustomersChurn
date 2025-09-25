import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
#import matplotlib
#matplotlib.use('Agg')  # Koristi 'Agg' backend koji ne zahteva GUI

import seaborn as sns

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.metrics import recall_score
from sklearn.metrics import classification_report
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import AdaBoostClassifier
# cross-validation and hyperparameter tuning
from sklearn.model_selection import cross_val_score, KFold
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import SelectFromModel
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss
from collections import Counter
from xgboost import XGBClassifier # type: ignore
from scipy import stats
import joblib
import warnings

#from pandas.core.common import SettingWithCopyWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
#warnings.simplefilter(action='ignore', category=SettingWithCopyWarning)

dataset = pd.read_csv('Customer-Churn-Records.csv', encoding='utf-8')

# print(dataset.info())
# Provera - da li u setu podataka postoje nedostajuće vrednosti (NaN)?
dataset.isnull().sum()        # ne postoje
dataset = dataset.dropna()
print("Missing values: ", dataset.isnull().sum())

# da li postoje duplikati?
print("Duplicated data: ", dataset.duplicated().sum())

# Osnovna statistika o dataset-u - Get overall statistics
pd.set_option('display.max_columns', None)
#print(dataset.describe(include='all'))

# Dropping irrelevant features
dataset = dataset.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
dataset = dataset.drop(columns=['Complain'])

#print(dataset.head())

churning = dataset[dataset['Exited'] == 1]
churn_percentage = (churning.shape[0] / dataset.shape[0])*100
print(churn_percentage)
#print(dataset.columns)


churn = dataset['Exited'].value_counts().reset_index()
churn.columns = ['Exited', 'Count']

# print(churn.head())
plt.figure(figsize=(10, 8))
sns.barplot(x='Exited', y='Count', data=churn, palette=['#994c00', '#00994c'])
plt.title('How many customers are leaving?')
plt.xlabel('Exited')
plt.ylabel('Count')
plt.show()

# HIGHLY imbalanced set - prikaz:
plt.figure(figsize=(8, 5))
sns.kdeplot(x=dataset['Tenure'], hue=dataset['Exited'], legend=True)
plt.title('Relationship between Tenure and Churning')
plt.show()

#encoding categorical data
print(dataset['Geography'].unique())
# koliko je iz koje drzave churnovalo
def ratio(ax):
    length = len(ax.patches)
    count = 0
    churned = []
    not_churned = []

    for p in ax.patches:
        if count < length/2:
            not_churned.append(p.get_height())
        else:
            churned.append(p.get_height())
        count += 1

    print("Did not churn: ", not_churned)
    print("Churned: ", churned)

    ratio = []
    for i in range(len(not_churned)):
        ratio.append(churned[i] / not_churned[i])

    print("RATIO: ", ratio)

plt.figure(figsize=(8, 5))
cax = sns.countplot(x=dataset['Geography'], hue=dataset['Exited'], legend=True)
plt.xticks(rotation=90)
plt.title('Churning Ratio by Countries')
plt.show()


ccax = sns.barplot(x=dataset['Geography'], y='Count', data=churn, palette="Set2")
plt.xticks(rotation=90)
plt.title('Churning by Countries')
plt.show()
#print(ratio(ccax))

print(dataset['Gender'].unique())
plt.figure(figsize=(8, 5))
gax = sns.countplot(x=dataset['Gender'], hue=dataset['Exited'], legend=True)
plt.xticks(rotation=90)
plt.title('Churning Ratio by Gender')
plt.show()
#print(ratio(gax))

female_churn = (churning[churning['Gender'] == 'Female'].shape[0] / dataset[dataset['Gender'] == 'Female'].shape[0]) * 100
male_churn = (churning[churning['Gender'] == 'Male'].shape[0] / dataset[dataset['Gender'] == 'Male'].shape[0]) * 100
if (female_churn > male_churn):
    print("Female customers are more likely to churn!")
elif (female_churn < male_churn):
    print("Male customers are more likely to churn!")
else:
    print("Both genders have the same churning rate!")

plt.figure(figsize=(8, 5))
tax = sns.countplot(x=dataset['Tenure'], hue=dataset['Exited'], legend=True)
plt.xticks(rotation=90)
plt.title('Churning Ratio by Tenure')
plt.show()
#print(ratio(tax))

plt.figure(figsize=(8, 5))
ccax = sns.countplot(x=dataset['HasCrCard'], hue=dataset['Exited'], legend=True)
plt.xticks(rotation=90)
plt.title('Churning Ratio by Credit Card Possession')
plt.show()
#print(ratio(ccax))

plt.figure(figsize=(8, 5))
amax = sns.countplot(x=dataset['IsActiveMember'], hue=dataset['Exited'], legend=True)
plt.xticks(rotation=90)
plt.title('Churning Ratio by Member Activity')
plt.show()
#print(ratio(amax))

print(dataset['NumOfProducts'].unique())
plt.figure(figsize=(8, 5))
nopax = sns.lineplot(x=dataset['NumOfProducts'], y=dataset['IsActiveMember'], hue=dataset['Exited'], legend=True)
plt.xticks(rotation=90)
plt.title('Churning Ratio by Number Of Products')
plt.show()
#print(ratio(nopax))

plt.figure(figsize=(10, 6))
csax = sns.histplot(x=dataset['CreditScore'], hue=dataset['Exited'], legend=True)
plt.title('Churning Ratio by Credit Score')
plt.show()
#print(ratio(csax))
#Good Credit Score less likely to churn, low to midrange more likely

plt.figure(figsize=(10, 6))
ctax = sns.histplot(x=dataset['Card Type'], hue=dataset['Exited'], legend=True)
plt.title('Churning Ratio by Card Type')
plt.show()
#print(ratio(ctax))


def distribution(dataset, x, y, hue, feature):
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    sns.boxplot(ax=axes[0], x=x, y=y, showmeans=True, palette='muted', data=dataset)
    axes[0].set_title(f'Boxplot of {feature} by Churn Status')

    plt.tight_layout()
    plt.show()

dataset_backup = dataset.copy()
dataset_backup['Churn Status'] = dataset_backup['Exited'].map({1: 'Churn', 0: 'Retain'})

# distribution(dataset_backup, 'Churn Status', 'Age', 'Churn Status', 'Age')

#not handling imbalanced
#plt.figure(figsize=(15, 10))
print(dataset['Exited'].value_counts())
#sns.countplot(dataset['Exited'])

# Pravljenje DataFrame-a sa metrikama za jedan model
def model_report(accuracy, precision, recall, f1s, roc_auc, cm):
    model_results = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC'],
        'Value': [accuracy, precision, recall, f1s, roc_auc]
    })
    print("=" * 50)
    print("Model Evaluation Results")
    print("=" * 50)
    print(model_results)
    print("=" * 55)
    print("Confusion Matrix:\n\n", cm)
    print("=" * 55)

def traintest_report(train_acc, train_prec, train_recall, train_rocauc,
                     test_acc, test_prec, test_recall, test_rocauc):
    print("-" * 30)
    print("Train Data")
    print("Accuracy :", train_acc)
    print("Precision:", train_prec)
    print("Recall   :", train_recall)
    print("ROC-AUC  :", train_rocauc)
    print("-" * 30)
    print("Test Data")
    print("Accuracy :", test_acc)
    print("Precision:", test_prec)
    print("Recall   :", test_recall)
    print("ROC-AUC  :", test_rocauc)
    print("-" * 30)

dataset.Exited.plot.hist(legend=True)
print("Number of Churned: ", (dataset.Exited==1).sum())
dataset = pd.get_dummies(dataset, drop_first=True)

bool_columns = ['Geography_Germany', 'Geography_Spain', 'Gender_Male', 'Card Type_GOLD', 'Card Type_PLATINUM', 'Card Type_SILVER']
dataset[bool_columns] = dataset[bool_columns].astype(int)
# Checking if all columns are numeric
# print(dataset.dtypes)

def remove_outliers(dataset, columns, threshold=3):
    for column in columns:
        z = np.abs(stats.zscore(dataset[column]))
        dataset = dataset[(z < threshold) | (dataset[column].isnull())]
    return dataset

selected_columns = ['Age', 'CreditScore', 'Balance', 'EstimatedSalary',
                    'Geography_Germany', 'Geography_Spain', 'Gender_Male',
                    'Card Type_GOLD', 'Card Type_PLATINUM', 'Card Type_SILVER']
clean_dataset = remove_outliers(dataset, selected_columns)
print(clean_dataset.shape)

correlation_matrix = dataset.corr()
plt.figure(figsize=(16, 9))
sns.heatmap(correlation_matrix, annot=True)
plt.show()

correlation = dataset.corrwith(dataset['Exited'])
correlation.plot.bar(figsize=(16, 9), title='Correlated with Exited Column', rot=45, grid=True)
plt.show()

def plot_cm(cm, model):
    plt.figure(figsize=(10, 7))
    plt.suptitle(f'Confusion Matrix of {model}', y=1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Exited', 'Exited'],
                    yticklabels=['Not Exited', 'Exited'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
    # set figure size and title

def roc_kriva(fpr, tpr, auc, model_name):
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.show()

# Define features and target
X = clean_dataset.drop('Exited', axis=1)
y = clean_dataset['Exited']
column_names = X.columns.tolist()
# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

# handling imbalanced data with NearMiss
ns = NearMiss()
print("Original dataset shape:", Counter(y_train))
X_train_resampled, y_train_resampled = ns.fit_resample(X_train, y_train) # type: ignore
print("Resample dataset shape:", Counter(y_train_resampled))

# Feature scaling
standard = StandardScaler()
X_train_resampled = standard.fit_transform(X_train_resampled) # type: ignore
X_test = standard.transform(X_test)

# KNN and elbow method
'''
def KNN_elbow(X_train, X_test, y_train, y_test):
    error_rates = []
    k_range = range(1, 31)

    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_predict = knn.predict(X_test)
        error = np.mean(y_predict != y_test)
        error_rates.append(error)

    plt.figure(figsize=(10, 6))
    plt.plot(k_range, error_rates, marker='o', linestyle='--')
    plt.xlabel('Neighbors (k)')
    plt.ylabel('Error rate')
    plt.title('Elbow method')
    plt.show()

    # Choosing the best k based on the elbow method
    optimal_k = k_range[np.argmin(error_rates)]
    print(f"Optimal number of neighbors: {optimal_k}")

    # Evaluating the model with optimal k
    knn_optimal = KNeighborsClassifier(n_neighbors=optimal_k)
    knn_optimal.fit(X_train, y_train)
    y_predict = knn_optimal.predict(X_test)

    print(f"Results for KNN with k={optimal_k}:")
    print("Accuracy: ", accuracy_score(y_test, y_predict))
    print("Precision: ", precision_score(y_test, y_predict, average='weighted'))  # Adjust if binary classification
    print("Recall: ", recall_score(y_test, y_predict, average='weighted'))        # Adjust if binary classification
    print("F1 Score: ", f1_score(y_test, y_predict, average='weighted'))           # Adjust if binary classification
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_predict))
    print("--------------------------------------")

# Assuming the variables X_train_resampled, X_test, y_train_resampled, and y_test are defined in your script:
KNN_elbow(X_train_resampled, X_test, y_train_resampled, y_test)
'''

naivebc = GaussianNB()
naivebc.fit(X_train_resampled, y_train_resampled)
y_predict1 = naivebc.predict(X_test)
# metrics for Naive Bayes
accuracy1 = accuracy_score(y_test, y_predict1)
precision1 = precision_score(y_test, y_predict1)
recall1 = recall_score(y_test, y_predict1)
f1s1 = f1_score(y_test, y_predict1)
cm1 = confusion_matrix(y_test, y_predict1)
rocauc1 = roc_auc_score(y_test, y_predict1)
model_report(accuracy1, precision1, recall1, f1s1, rocauc1, cm1)

model1 = 'Naive Bayes'
plot_cm(cm1, model1)

kf = KFold(n_splits=10, shuffle=True, random_state=42)
# the cross-validation recall and ROC-AUC  for the untuned NB classifier
NB_cv_acc_before_tuned = cross_val_score(naivebc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='accuracy').mean()
NB_cv_prec_before_tuned = cross_val_score(naivebc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='precision').mean()
NB_cv_recall_before_tuned = cross_val_score(naivebc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='recall').mean()
NB_cv_rocauc_before_tuned = cross_val_score(naivebc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='roc_auc').mean()

# print the cross-validation results
print(f"The cross-validation recall and ROC-AUC score for untuned {model1} after a 10 fold cross validation:")
print("Accuracy   :", NB_cv_acc_before_tuned)
print("Precision  :", NB_cv_prec_before_tuned)
print("Recall     :", NB_cv_recall_before_tuned)
print("ROC-AUC    :", NB_cv_rocauc_before_tuned)

parameters_grid1 = {'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]}
NB_grid_acc = GridSearchCV(naivebc, parameters_grid1, cv=kf, n_jobs=-1, scoring='accuracy')
NB_grid_prec = GridSearchCV(naivebc, parameters_grid1, cv=kf, n_jobs=-1, scoring='precision')
NB_grid_recall = GridSearchCV(naivebc, parameters_grid1, cv=kf, n_jobs=-1, scoring='recall')
NB_grid_rocauc = GridSearchCV(naivebc, parameters_grid1, cv=kf, n_jobs=-1, scoring='roc_auc')
# perform grid search for recall and ROC-AUC score
NB_grid_acc.fit(X_train_resampled, y_train_resampled)
NB_grid_prec.fit(X_train_resampled, y_train_resampled)
NB_grid_recall.fit(X_train_resampled, y_train_resampled)
NB_grid_rocauc.fit(X_train_resampled, y_train_resampled)

best_hyperparams_acc = NB_grid_acc.best_params_
best_hyperparams_prec = NB_grid_prec.best_params_
best_hyperparams_recall = NB_grid_recall.best_params_
best_hyperparams_rocauc = NB_grid_rocauc.best_params_
print("Best hyperparameters for recall and ROC-AUC:")
print("Accuracy   :", best_hyperparams_acc)
print("Precision  :", best_hyperparams_prec)
print("Recall   :\n", best_hyperparams_recall)
print("ROC-AUC  :\n", best_hyperparams_rocauc)

NB_cv_acc_after_tuned = NB_grid_acc.best_score_
NB_cv_prec_after_tuned = NB_grid_prec.best_score_
NB_cv_recall_after_tuned = NB_grid_recall.best_score_
NB_cv_rocauc_after_tuned = NB_grid_rocauc.best_score_
print(f"\nThe cross-validation recall and ROC-AUC score for tuned {model1} after a 10 fold cross validation:")
print("Accuracy   :", NB_cv_acc_after_tuned)
print("Precision  :", NB_cv_prec_after_tuned)
print("Recall   :", NB_cv_recall_after_tuned)
print("ROC-AUC  :", NB_cv_rocauc_after_tuned)

best_nb_model = NB_grid_recall.best_estimator_
NB_best_for_train_acc = cross_val_score(best_nb_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='accuracy').mean()
NB_best_for_train_prec = cross_val_score(best_nb_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='precision').mean()
NB_best_for_test_acc = cross_val_score(best_nb_model, X_test, y_test,
                                            cv=kf, n_jobs=-1, scoring='accuracy').mean()
NB_best_for_test_prec = cross_val_score(best_nb_model, X_test, y_test,
                                             cv=kf, n_jobs=-1, scoring='precision').mean()

NB_best_for_train_recall = cross_val_score(best_nb_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='recall').mean()
NB_best_for_train_rocauc = cross_val_score(best_nb_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='roc_auc').mean()
NB_best_for_test_recall = cross_val_score(best_nb_model, X_test, y_test,
                                            cv=kf, n_jobs=-1, scoring='recall').mean()
NB_best_for_test_rocauc = cross_val_score(best_nb_model, X_test, y_test,
                                             cv=kf, n_jobs=-1, scoring='roc_auc').mean()

traintest_report(NB_best_for_train_acc, NB_best_for_train_prec, NB_best_for_train_recall, NB_best_for_train_rocauc,
                 NB_best_for_test_acc, NB_best_for_test_prec, NB_best_for_test_recall, NB_best_for_test_rocauc)

fpr, tpr, _ = roc_curve(y_test, y_predict1)
roc_kriva(fpr, tpr, roc_auc_score(y_test, y_predict1), 'Naive Bayes')

# POSLEDNJA TACKA
selector = SelectFromModel(RandomForestClassifier(n_estimators=100))
selector.fit(X_train_resampled, y_train_resampled)
X_train_selected = selector.transform(X_train_resampled)
X_test_selected = selector.transform(X_test)


print("NAJBITNIJI ATRIBUTI")
naivebc = GaussianNB()
naivebc.fit(X_train_selected, y_train_resampled)
y_predict1 = naivebc.predict(X_test_selected)
accuracy1 = accuracy_score(y_test, y_predict1)
precision1 = precision_score(y_test, y_predict1)
recall1 = recall_score(y_test, y_predict1)
f1s1 = f1_score(y_test, y_predict1)
cm1 = confusion_matrix(y_test, y_predict1)
rocauc1 = roc_auc_score(y_test, y_predict1)
model_report(accuracy1, precision1, recall1, f1s1, rocauc1, cm1)


# Random Forest Classifier
rfc = RandomForestClassifier(class_weight='balanced')
rfc.fit(X_train_resampled, y_train_resampled)
y_predict2 = rfc.predict(X_test)
# metrics for Naive Bayes
accuracy2 = accuracy_score(y_test, y_predict2)
precision2 = precision_score(y_test, y_predict2)
recall2 = recall_score(y_test, y_predict2)
f1s2 = f1_score(y_test, y_predict2)
cm2 = confusion_matrix(y_test, y_predict2)
rocauc2 = roc_auc_score(y_test, y_predict2)
model_report(accuracy2, precision2, recall2, f1s2, rocauc2, cm2)

model2 = 'Random Forest'
plot_cm(cm2, model2)

# the cross-validation recall and ROC-AUC  for the untuned NB classifier
RF_cv_acc_before_tuned = cross_val_score(rfc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='accuracy').mean()
RF_cv_prec_before_tuned = cross_val_score(rfc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='precision').mean()
RF_cv_recall_before_tuned = cross_val_score(rfc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='recall').mean()
RF_cv_rocauc_before_tuned = cross_val_score(rfc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='roc_auc').mean()
# print the cross-validation results
print(f"The cross-validation recall and ROC-AUC score for untuned {model2} after a 10 fold cross validation:")
print("Accuracy   :", RF_cv_acc_before_tuned)
print("Precision  :", RF_cv_prec_before_tuned)
print("Recall     :", RF_cv_recall_before_tuned)
print("ROC-AUC    :", RF_cv_rocauc_before_tuned)

parameters_grid2 = {
    'n_estimators': [50, 100],
    'max_depth': [None, 5, 10],
    'max_features': ['sqrt', 'log2', None],
    'random_state': [0, 42]
}
RF_grid_acc = GridSearchCV(rfc, parameters_grid2, cv=kf, n_jobs=-1, scoring='accuracy')
RF_grid_prec = GridSearchCV(rfc, parameters_grid2, cv=kf, n_jobs=-1, scoring='precision')
RF_grid_recall = GridSearchCV(rfc, parameters_grid2, cv=kf, n_jobs=-1, scoring='recall')
RF_grid_rocauc = GridSearchCV(rfc, parameters_grid2, cv=kf, n_jobs=-1, scoring='roc_auc')
# perform grid search for recall and ROC-AUC score
RF_grid_acc.fit(X_train_resampled, y_train_resampled)
RF_grid_prec.fit(X_train_resampled, y_train_resampled)
RF_grid_recall.fit(X_train_resampled, y_train_resampled)
RF_grid_rocauc.fit(X_train_resampled, y_train_resampled)

best_hyperparams_acc = RF_grid_acc.best_params_
best_hyperparams_prec = RF_grid_prec.best_params_
best_hyperparams_recall = RF_grid_recall.best_params_
best_hyperparams_rocauc = RF_grid_rocauc.best_params_
print("Best hyperparameters for recall and ROC-AUC:")
print("Accuracy   :", best_hyperparams_acc)
print("Precision  :", best_hyperparams_prec)
print("Recall     :", best_hyperparams_recall)
print("ROC-AUC    :", best_hyperparams_rocauc)

RF_cv_acc_after_tuned = RF_grid_acc.best_score_
RF_cv_prec_after_tuned = RF_grid_prec.best_score_
RF_cv_recall_after_tuned = RF_grid_recall.best_score_
RF_cv_rocauc_after_tuned = RF_grid_rocauc.best_score_
print(f"\nThe cross-validation recall and ROC-AUC score for tuned {model2} after a 10 fold cross validation:")
print("Accuracy   :", RF_cv_acc_after_tuned)
print("Precision  :", RF_cv_prec_after_tuned)
print("Recall     :", RF_cv_recall_after_tuned)
print("ROC-AUC    :", RF_cv_rocauc_after_tuned)

best_rf_model = RF_grid_recall.best_estimator_
RF_best_for_train_acc = cross_val_score(best_rf_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='accuracy').mean()
RF_best_for_train_prec = cross_val_score(best_rf_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='precision').mean()
RF_best_for_test_acc = cross_val_score(best_rf_model, X_test, y_test,
                                            cv=kf, n_jobs=-1, scoring='accuracy').mean()
RF_best_for_test_prec = cross_val_score(best_rf_model, X_test, y_test,
                                             cv=kf, n_jobs=-1, scoring='precision').mean()

RF_best_for_train_recall = cross_val_score(best_rf_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='recall').mean()
RF_best_for_train_rocauc = cross_val_score(best_rf_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='roc_auc').mean()
RF_best_for_test_recall = cross_val_score(best_rf_model, X_test, y_test,
                                            cv=kf, n_jobs=-1).mean()
RF_best_for_test_rocauc = cross_val_score(best_rf_model, X_test, y_test,
                                             cv=kf, n_jobs=-1, scoring='roc_auc').mean()
traintest_report(RF_best_for_train_acc, RF_best_for_train_prec, RF_best_for_train_recall, RF_best_for_train_rocauc,
                 RF_best_for_test_acc, RF_best_for_test_prec, RF_best_for_test_recall, RF_best_for_test_rocauc)

fpr, tpr, _ = roc_curve(y_test, y_predict2)
roc_kriva(fpr, tpr, roc_auc_score(y_test, y_predict2), 'Naive Bayes')

# POSLEDNJA TACKA
selector = SelectFromModel(RandomForestClassifier(n_estimators=100))
selector.fit(X_train_resampled, y_train_resampled)
X_train_selected = selector.transform(X_train_resampled)
X_test_selected = selector.transform(X_test)

print("NAJBITNIJI ATRIBUTI")
rfc = RandomForestClassifier()
rfc.fit(X_train_selected, y_train_resampled)
y_predict2 = rfc.predict(X_test_selected)
accuracy2 = accuracy_score(y_test, y_predict2)
precision2 = precision_score(y_test, y_predict2)
recall2 = recall_score(y_test, y_predict2)
f1s2 = f1_score(y_test, y_predict2)
cm2 = confusion_matrix(y_test, y_predict2)
rocauc2 = roc_auc_score(y_test, y_predict2)
model_report(accuracy2, precision2, recall2, f1s2, rocauc2, cm2)

# ADABoost
abc = AdaBoostClassifier()
abc.fit(X_train_resampled, y_train_resampled)
y_predict3 = abc.predict(X_test)
# metrics for AdaBoost
accuracy3 = accuracy_score(y_test, y_predict3)
precision3 = precision_score(y_test, y_predict3)
recall3 = recall_score(y_test, y_predict3)
f1s3 = f1_score(y_test, y_predict3)
cm3 = confusion_matrix(y_test, y_predict3)
rocauc3 = roc_auc_score(y_test, y_predict3)
model_report(accuracy3, precision3, recall3, f1s3, rocauc3, cm3)
model3 = 'ADABoost'
plot_cm(cm3, model3)

# compute the cross-validation recall scores and ROC-AUC scores for the untuned ADA classifier
ADA_cv_acc_before_tuned = cross_val_score(abc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='accuracy').mean()
ADA_cv_prec_before_tuned = cross_val_score(abc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='precision').mean()
ADA_cv_recall_before_tuned = cross_val_score(abc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='recall').mean()
ADA_cv_rocauc_before_tuned = cross_val_score(abc, X_train_resampled, y_train_resampled,
                                            cv=kf, n_jobs=-1, scoring='roc_auc').mean()

# print the cross-validation results
print(f"The cross-validation recall and ROC-AUC score for untuned {model3} after a 10 fold cross validation:")
print("Accuracy   :", ADA_cv_acc_before_tuned)
print("Precision  :", ADA_cv_prec_before_tuned)
print("Recall     :", ADA_cv_recall_before_tuned)
print("ROC-AUC    :", ADA_cv_rocauc_before_tuned)
#print(abc.get_params())

parameters_grid3 = {
    'n_estimators': [100, 300, 500, 600],
    'learning_rate': [0.01, 0.08, 0.1, 0.5, 1.0]
}

ADA_grid_acc = GridSearchCV(abc, parameters_grid3, cv=kf, n_jobs=-1, scoring='accuracy')
ADA_grid_prec = GridSearchCV(abc, parameters_grid3, cv=kf, n_jobs=-1, scoring='precision')
ADA_grid_recall = GridSearchCV(abc, parameters_grid3, cv=kf, n_jobs=-1, scoring='recall')
ADA_grid_rocauc = GridSearchCV(abc, parameters_grid3, cv=kf, n_jobs=-1, scoring='roc_auc')
# perform grid search for recall and ROC-AUC score
ADA_grid_acc.fit(X_train_resampled, y_train_resampled)
ADA_grid_prec.fit(X_train_resampled, y_train_resampled)
ADA_grid_recall.fit(X_train_resampled, y_train_resampled)
ADA_grid_rocauc.fit(X_train_resampled, y_train_resampled)

best_hyperparams_acc = ADA_grid_acc.best_params_
best_hyperparams_prec = ADA_grid_prec.best_params_
best_hyperparams_recall = ADA_grid_recall.best_params_
best_hyperparams_rocauc = ADA_grid_rocauc.best_params_
print("Best hyperparameters for recall and ROC-AUC:")
print("Accuracy   :", best_hyperparams_acc)
print("Precision  :", best_hyperparams_prec)
print("Recall   :\n", best_hyperparams_recall)
print("ROC-AUC  :\n", best_hyperparams_rocauc)

ADA_cv_acc_after_tuned = ADA_grid_acc.best_score_
ADA_cv_prec_after_tuned = ADA_grid_prec.best_score_
ADA_cv_recall_after_tuned = ADA_grid_recall.best_score_
ADA_cv_rocauc_after_tuned = ADA_grid_rocauc.best_score_
print(f"\nThe cross-validation recall and ROC-AUC score for tuned {model3} after a 10 fold cross validation:")
print("Accuracy   :", ADA_cv_acc_after_tuned)
print("Precision  :", ADA_cv_prec_after_tuned)
print("Recall     :", ADA_cv_recall_after_tuned)
print("ROC-AUC    :", ADA_cv_rocauc_after_tuned)

best_ada_model = ADA_grid_rocauc.best_estimator_
ADA_best_for_train_acc = cross_val_score(best_ada_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='accuracy').mean()
ADA_best_for_train_prec = cross_val_score(best_ada_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='precision').mean()
ADA_best_for_test_acc = cross_val_score(best_ada_model, X_test, y_test,
                                            cv=kf, n_jobs=-1, scoring='accuracy').mean()
ADA_best_for_test_prec = cross_val_score(best_ada_model, X_test, y_test,
                                             cv=kf, n_jobs=-1, scoring='precision').mean()

ADA_best_for_train_recall = cross_val_score(best_ada_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='recall').mean()
ADA_best_for_train_rocauc = cross_val_score(best_ada_model, X_train_resampled, y_train_resampled,
                                             cv=kf, n_jobs=-1, scoring='roc_auc').mean()
ADA_best_for_test_recall = cross_val_score(best_ada_model, X_test, y_test,
                                            cv=kf, n_jobs=-1).mean()
ADA_best_for_test_rocauc = cross_val_score(best_ada_model, X_test, y_test,
                                             cv=kf, n_jobs=-1, scoring='roc_auc').mean()
traintest_report(ADA_best_for_train_acc, ADA_best_for_train_prec, ADA_best_for_train_recall, ADA_best_for_train_rocauc,
                 ADA_best_for_test_acc, ADA_best_for_test_prec, ADA_best_for_test_recall, ADA_best_for_test_rocauc)

fpr, tpr, _ = roc_curve(y_test, y_predict2)
roc_kriva(fpr, tpr, roc_auc_score(y_test, y_predict2), 'ADABoost')

# POSLEDNJA TACKA
selector = SelectFromModel(AdaBoostClassifier)
selector.fit(X_train_resampled, y_train_resampled)
X_train_selected = selector.transform(X_train_resampled)
X_test_selected = selector.transform(X_test)

print("NAJBITNIJI ATRIBUTI")
abc = AdaBoostClassifier()
abc.fit(X_train_selected, y_train_resampled)
y_predict3 = rfc.predict(X_test_selected)
accuracy3 = accuracy_score(y_test, y_predict3)
precision3 = precision_score(y_test, y_predict3)
recall3 = recall_score(y_test, y_predict3)
f1s3 = f1_score(y_test, y_predict3)
cm3 = confusion_matrix(y_test, y_predict3)
rocauc3 = roc_auc_score(y_test, y_predict3)
model_report(accuracy3, precision3, recall3, f1s3, rocauc3, cm3)

'''
y_proba_naivebc = naivebc.predict_proba(X_test)[:, 1]
y_proba_rfc = rfc.predict_proba(X_test)[:, 1]
y_proba_ada = abc.predict_proba(X_test)[:, 1]

# Prikazivanje svih ROC krivih na jednom grafikonu
y_probas = [y_proba_naivebc, y_proba_rfc, y_proba_ada]
model_names = ['Naive Bayes', 'Random Forest', 'AdaBoost']
plot_roc_curve(y_test, y_probas, model_names)
'''
