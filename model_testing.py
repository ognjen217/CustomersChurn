import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, log_loss, roc_curve, auc
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.ensemble import StackingClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

def ensemble_classification(X_train, X_test, y_train, y_test):
    # Definisanje osnovnih klasifikatora za stacking
    base_models = [
        ('decision_tree', DecisionTreeClassifier(max_depth=6)),
        ('svm', SVC(kernel='linear', probability=True))
    ]

    # Definisanje modela
    stacking_model = StackingClassifier(verbose=1, estimators=base_models, final_estimator=DecisionTreeClassifier())
    bagging_model = BaggingClassifier(verbose=1, estimator=DecisionTreeClassifier(max_depth=6), n_estimators=30, max_samples=0.5, random_state=42)
    boosting_model = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=6), n_estimators=70, algorithm='SAMME', random_state=42)

    models = [stacking_model, bagging_model, boosting_model]
    model_names = ['Stacking', 'Bagging', 'Boosting']
    
    # Hiperparametri za Grid Search
    param_grid_stacking = {
        'final_estimator__max_depth': [None, 10, 20],
        'final_estimator__min_samples_split': [2, 5, 10]
    }
    param_grid_bagging = {
        'n_estimators': [10, 20, 30],
        'max_samples': [0.5, 0.75, 1.0]
    }
    param_grid_boosting = {
        'n_estimators': [30, 50, 70],
        'learning_rate': [0.01, 0.1, 0.5]
    }

    param_grids = [param_grid_stacking, param_grid_bagging, param_grid_boosting]
    
    best_models = []

    # Izvrši Grid Search i pronađi najbolje modele
    for model, param_grid, name in zip(models, param_grids, model_names):
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=2)
        grid_search.fit(X_train, y_train)
        best_models.append(grid_search.best_estimator_)
        print(f"Najbolji parametri za {name}: {grid_search.best_params_}")

    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    aucs = []
    log_losses = []

    # Validacija i prikaz rezultata svakog kruga validacije
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    for model, name in zip(best_models, model_names):
        fold_accuracies = []
        fold_precisions = []
        fold_recalls = []
        fold_f1_scores = []
        fold_aucs = []
        fold_log_losses = []
        
        for train_index, val_index in kfold.split(X_train):
            X_fold_train, X_fold_val = X_train[train_index], X_train[val_index]
            y_fold_train, y_fold_val = y_train[train_index], y_train[val_index]
            
            model.fit(X_fold_train, y_fold_train)
            y_fold_pred = model.predict(X_fold_val)
            y_fold_pred_proba = model.predict_proba(X_fold_val)[:, 1]
            
            fold_accuracies.append(accuracy_score(y_fold_val, y_fold_pred))
            fold_precisions.append(precision_score(y_fold_val, y_fold_pred))
            fold_recalls.append(recall_score(y_fold_val, y_fold_pred))
            fold_f1_scores.append(f1_score(y_fold_val, y_fold_pred))
            fold_aucs.append(roc_auc_score(y_fold_val, y_fold_pred_proba))
            fold_log_losses.append(log_loss(y_fold_val, y_fold_pred_proba))
        
        print(f"\n{name} - K-Fold Validation Results:")
        print(f"Accuracies: {fold_accuracies}")
        print(f"Precisions: {fold_precisions}")
        print(f"Recalls: {fold_recalls}")
        print(f"F1 Scores: {fold_f1_scores}")
        print(f"AUCs: {fold_aucs}")
        print(f"Log Losses: {fold_log_losses}")
        

        accuracies.append(np.mean(fold_accuracies))
        precisions.append(np.mean(fold_precisions))
        recalls.append(np.mean(fold_recalls))
        f1_scores.append(np.mean(fold_f1_scores))
        aucs.append(np.mean(fold_aucs))
        log_losses.append(np.mean(fold_log_losses))

    # Evaluacija na testnom skupu
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for i, (model, name) in enumerate(zip(best_models, model_names)):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        log_loss_value = log_loss(y_test, y_pred_proba)
        
        print(f"\nIzveštaj o klasifikaciji za {name}:\n", classification_report(y_test, y_pred))
        conf_matrix = confusion_matrix(y_test, y_pred)
        print(f"Matrica konfuzije za {name}:\n", conf_matrix)

        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'Matrica konfuzije za {name}')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')

        # ROC kriva
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (area = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve for {name}')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.show()
        
        print(f"AUC: {auc}")
        print(f"Log Loss: {log_loss_value}")

    plt.tight_layout()
    plt.show()

    # Plot accuracy
    plt.figure(figsize=(8, 6))
    plt.bar(model_names, accuracies, color='skyblue')
    plt.title('Mean Accuracy of Models (K-Fold Validation)')
    plt.xlabel('Model')
    plt.ylabel('Mean Accuracy')
    plt.show()

    # Plot other metrics
    plt.figure(figsize=(10, 6))
    plt.plot(model_names, precisions, marker='o', label='Precision', color='blue')
    plt.plot(model_names, recalls, marker='o', label='Recall', color='green')
    plt.plot(model_names, f1_scores, marker='o', label='F1 Score', color='orange')
    plt.plot(model_names, aucs, marker='o', label='AUC', color='red')
    plt.plot(model_names, log_losses, marker='o', label='Log Loss', color='purple')
    plt.title('Mean Precision, Recall, F1 Score, AUC, and Log Loss of Models (K-Fold Validation)')
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.show()
