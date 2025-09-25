import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GridSearchCV
from sklearn.base import BaseEstimator, ClassifierMixin

# Učitavanje podataka iz CSV fajlova
train_data = pd.read_csv('resampled_balanced_dataset_cutted_train.csv')
test_data = pd.read_csv('resampled_balanced_dataset_cutted_test.csv')

# Pretpostavimo da poslednja kolona sadrži oznake (labels)
X_train = train_data.iloc[:, :-1].values
y_train = train_data.iloc[:, -1].values
X_test = test_data.iloc[:, :-1].values
y_test = test_data.iloc[:, -1].values

# KNN algoritam


class KNN(BaseEstimator, ClassifierMixin):
    def __init__(self, k=3, metric='euclidean', weights='uniform'):
        self.k = k
        self.metric = metric
        self.weights = weights

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)

    def _predict(self, x):
        # Izračunavanje udaljenosti između x i svih tačaka u trening skupu
        distances = pairwise_distances([x], self.X_train, metric=self.metric)[ # type: ignore
            0]  # type: ignore
        # Pronalaženje indeksa k najbližih suseda
        k_indices = np.argsort(distances)[:self.k]
        # Pronalaženje klasa k najbližih suseda
        k_nearest_labels = [self.y_train[i] for i in k_indices]

        if self.weights == 'uniform':
            # Većinsko glasanje
            most_common = Counter(k_nearest_labels).most_common(1)
            return most_common[0][0]
        elif self.weights == 'distance':
            # Ponderisano glasanje
            k_distances = distances[k_indices]
            weighted_votes = {}
            for i, label in enumerate(k_nearest_labels):
                if label in weighted_votes:
                    weighted_votes[label] += 1 / k_distances[i]
                else:
                    weighted_votes[label] = 1 / k_distances[i]
            return max(weighted_votes, key=weighted_votes.get)  # type: ignore


def evaluate_model(predictions, y_test):
    # Evaluacija modela
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average='weighted')
    recall = recall_score(y_test, predictions, average='weighted')
    f1 = f1_score(y_test, predictions, average='weighted')
    print(f'Accuracy: {accuracy}')
    print(f'Recall: {recall}')
    print(f'Precision: {precision}')
    print(f'F1: {f1}')
    print(f'Classification report:\n{
          classification_report(y_test, predictions)}')

    # Prikaz matrice konfuzije
    conf_matrix = confusion_matrix(y_test, predictions)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Purples')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

# Elbow metoda za određivanje optimalnog broja klastera (k)


def elbow_method(X, y, max_k=10):
    distortions = []
    for k in range(1, max_k+1, 2):
        knn = KNN(k=k)
        knn.fit(X, y)
        preds = knn.predict(X)
        distortion = np.sum((preds - y) ** 2) / len(y)
        distortions.append(distortion)

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, max_k+1, 2), distortions, marker='o')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Distortion')
    plt.title('Elbow Method for Optimal k')
    plt.show()


# Definicija parametara za grid search
param_grid = {
    'k': [1, 3, 5, 7, 9],
    'metric': ['euclidean', 'manhattan', 'minkowski'],
    'weights': ['uniform', 'distance']
}

# Kreiranje GridSearchCV objekta
grid_search = GridSearchCV(KNN(), param_grid, cv=5,
                           scoring='accuracy', verbose=1)
grid_search.fit(X_train, np.array(y_train))  # type: ignore

# Najbolji hiperparametri
print(f'Best parameters: {grid_search.best_params_}')
print(f'Best score: {grid_search.best_score_}')

# Treniranje KNN modela sa najboljim hiperparametrima
best_knn = grid_search.best_estimator_
best_knn.fit(X_train, y_train)
predictions = best_knn.predict(X_test)

# Evaluacija modela
evaluate_model(predictions, y_test)

# Primena Elbow metode
elbow_method(X_train, y_train, max_k=10)
