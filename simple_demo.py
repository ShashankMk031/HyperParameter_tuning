"""
Simple Hyperparameter Tuning Demo
=================================

A simplified version that works with basic scikit-learn installation only.
This demonstrates the core concepts without requiring additional libraries.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def simple_hyperparameter_tuning():
    """Simple demonstration of hyperparameter tuning"""
    
    print("Loading Wine dataset...")
    wine = load_wine()
    X, y = wine.data, wine.target
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features for SVM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n" + "="*50)
    print("BASELINE MODELS")
    print("="*50)
    
    # Baseline Random Forest
    rf_baseline = RandomForestClassifier(random_state=42)
    rf_baseline.fit(X_train, y_train)
    rf_baseline_score = rf_baseline.score(X_test, y_test)
    print(f"Random Forest (baseline): {rf_baseline_score:.4f}")
    
    # Baseline SVM
    svm_baseline = SVC(random_state=42)
    svm_baseline.fit(X_train_scaled, y_train)
    svm_baseline_score = svm_baseline.score(X_test_scaled, y_test)
    print(f"SVM (baseline): {svm_baseline_score:.4f}")
    
    print("\n" + "="*50)
    print("GRID SEARCH TUNING")
    print("="*50)
    
    # Grid Search for Random Forest
    rf_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, None],
        'min_samples_split': [2, 5, 10]
    }
    
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    
    print("Tuning Random Forest...")
    rf_grid.fit(X_train, y_train)
    rf_tuned_score = rf_grid.score(X_test, y_test)
    
    print(f"Random Forest (tuned): {rf_tuned_score:.4f}")
    print(f"Best parameters: {rf_grid.best_params_}")
    print(f"Improvement: {rf_tuned_score - rf_baseline_score:.4f}")
    
    # Grid Search for SVM
    svm_param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'kernel': ['rbf', 'poly']
    }
    
    svm_grid = GridSearchCV(
        SVC(random_state=42),
        svm_param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    
    print("\nTuning SVM...")
    svm_grid.fit(X_train_scaled, y_train)
    svm_tuned_score = svm_grid.score(X_test_scaled, y_test)
    
    print(f"SVM (tuned): {svm_tuned_score:.4f}")
    print(f"Best parameters: {svm_grid.best_params_}")
    print(f"Improvement: {svm_tuned_score - svm_baseline_score:.4f}")
    
    print("\n" + "="*50)
    print("RANDOM SEARCH TUNING")
    print("="*50)
    
    # Random Search for Random Forest
    rf_param_dist = {
        'n_estimators': [10, 50, 100, 200, 300],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10, 15],
        'min_samples_leaf': [1, 2, 4, 6]
    }
    
    rf_random = RandomizedSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_dist,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42
    )
    
    print("Random search for Random Forest...")
    rf_random.fit(X_train, y_train)
    rf_random_score = rf_random.score(X_test, y_test)
    
    print(f"Random Forest (random search): {rf_random_score:.4f}")
    print(f"Best parameters: {rf_random.best_params_}")
    
    print("\n" + "="*50)
    print("RESULTS SUMMARY")
    print("="*50)
    
    results = {
        'Model': ['Random Forest', 'Random Forest', 'Random Forest', 'SVM', 'SVM'],
        'Method': ['Baseline', 'Grid Search', 'Random Search', 'Baseline', 'Grid Search'],
        'Accuracy': [rf_baseline_score, rf_tuned_score, rf_random_score, svm_baseline_score, svm_tuned_score]
    }
    
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False, float_format='%.4f'))
    
    # Find best model
    best_idx = results_df['Accuracy'].idxmax()
    best_result = results_df.loc[best_idx]
    
    print(f"\nBest performing model:")
    print(f"Model: {best_result['Model']}")
    print(f"Method: {best_result['Method']}")
    print(f"Accuracy: {best_result['Accuracy']:.4f}")
    
    # Detailed report for best model
    if best_result['Model'] == 'Random Forest':
        if best_result['Method'] == 'Grid Search':
            best_model = rf_grid.best_estimator_
            X_test_use = X_test
        else:  # Random Search
            best_model = rf_random.best_estimator_
            X_test_use = X_test
    else:  # SVM
        best_model = svm_grid.best_estimator_
        X_test_use = X_test_scaled
    
    y_pred = best_model.predict(X_test_use)
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))
    
    # Create simple visualization
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(results_df)), results_df['Accuracy'])
    plt.xlabel('Model Configuration')
    plt.ylabel('Accuracy')
    plt.title('Hyperparameter Tuning Results Comparison')
    plt.xticks(range(len(results_df)), 
               [f"{row['Model']}\n({row['Method']})" for _, row in results_df.iterrows()],
               rotation=45)
    plt.tight_layout()
    plt.savefig('Hyperparameter_tuning_Task_5/simple_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nVisualization saved as 'simple_results.png'")
    
    return results_df, best_model

if __name__ == "__main__":
    results, best_model = simple_hyperparameter_tuning()