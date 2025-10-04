"""
Hyperparameter Tuning Project
=============================

This project demonstrates various hyperparameter tuning techniques using the Wine dataset.
We'll compare Grid Search, Random Search, and Bayesian Optimization methods.

Dataset: Wine Recognition Dataset (sklearn built-in)
Problem: Multi-class classification (3 wine types)
Models: Random Forest, SVM, and XGBoost
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Try to import additional libraries for advanced tuning
try:
    from skopt import BayesSearchCV
    from skopt.space import Real, Integer
    BAYESIAN_AVAILABLE = True
except ImportError:
    BAYESIAN_AVAILABLE = False
    print("Scikit-optimize not available. Install with: pip install scikit-optimize")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

class HyperparameterTuner:
    """
    A comprehensive hyperparameter tuning class that demonstrates
    various optimization techniques.
    """
    
    def __init__(self):
        self.results = {}
        self.best_models = {}
        
    def load_and_prepare_data(self):
        """Load and prepare the Wine dataset"""
        print("Loading Wine dataset...")
        wine = load_wine()
        X, y = wine.data, wine.target
        
        # Create DataFrame for better visualization
        feature_names = wine.feature_names
        self.df = pd.DataFrame(X, columns=feature_names)
        self.df['target'] = y
        
        print(f"Dataset shape: {X.shape}")
        print(f"Number of classes: {len(np.unique(y))}")
        print(f"Class distribution: {np.bincount(y)}")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features (important for SVM)
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.X_train, self.X_test = X_train, X_test
        self.X_train_scaled, self.X_test_scaled = X_train_scaled, X_test_scaled
        self.y_train, self.y_test = y_train, y_test
        
        return X_train, X_test, y_train, y_test
    
    def baseline_models(self):
        """Train baseline models without hyperparameter tuning"""
        print("\n" + "="*50)
        print("BASELINE MODELS (Default Parameters)")
        print("="*50)
        
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42)
        }
        
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
        
        baseline_results = {}
        
        for name, model in models.items():
            # Use scaled data for SVM, original for tree-based models
            X_train_use = self.X_train_scaled if name == 'SVM' else self.X_train
            X_test_use = self.X_test_scaled if name == 'SVM' else self.X_test
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5, scoring='accuracy')
            
            # Train and test
            model.fit(X_train_use, self.y_train)
            train_score = model.score(X_train_use, self.y_train)
            test_score = model.score(X_test_use, self.y_test)
            
            baseline_results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'train_score': train_score,
                'test_score': test_score
            }
            
            print(f"\n{name}:")
            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"  Train Score: {train_score:.4f}")
            print(f"  Test Score: {test_score:.4f}")
        
        self.results['baseline'] = baseline_results
        return baseline_results    def gr
id_search_tuning(self):
        """Perform Grid Search hyperparameter tuning"""
        print("\n" + "="*50)
        print("GRID SEARCH HYPERPARAMETER TUNING")
        print("="*50)
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'SVM': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'kernel': ['rbf', 'poly', 'sigmoid']
            }
        }
        
        if XGBOOST_AVAILABLE:
            param_grids['XGBoost'] = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 4, 5, 6],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            }
        
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42)
        }
        
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
        
        grid_results = {}
        
        for name, model in models.items():
            print(f"\nTuning {name}...")
            
            # Use scaled data for SVM, original for tree-based models
            X_train_use = self.X_train_scaled if name == 'SVM' else self.X_train
            X_test_use = self.X_test_scaled if name == 'SVM' else self.X_test
            
            # Grid Search
            grid_search = GridSearchCV(
                model, 
                param_grids[name], 
                cv=5, 
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train_use, self.y_train)
            
            # Best model performance
            best_model = grid_search.best_estimator_
            train_score = best_model.score(X_train_use, self.y_train)
            test_score = best_model.score(X_test_use, self.y_test)
            
            grid_results[name] = {
                'best_params': grid_search.best_params_,
                'best_cv_score': grid_search.best_score_,
                'train_score': train_score,
                'test_score': test_score,
                'model': best_model
            }
            
            print(f"  Best parameters: {grid_search.best_params_}")
            print(f"  Best CV score: {grid_search.best_score_:.4f}")
            print(f"  Train score: {train_score:.4f}")
            print(f"  Test score: {test_score:.4f}")
        
        self.results['grid_search'] = grid_results
        return grid_results
    
    def random_search_tuning(self):
        """Perform Random Search hyperparameter tuning"""
        print("\n" + "="*50)
        print("RANDOM SEARCH HYPERPARAMETER TUNING")
        print("="*50)
        
        # Define parameter distributions for random search
        param_distributions = {
            'Random Forest': {
                'n_estimators': [10, 50, 100, 200, 300],
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10, 15],
                'min_samples_leaf': [1, 2, 4, 6],
                'max_features': ['auto', 'sqrt', 'log2']
            },
            'SVM': {
                'C': [0.01, 0.1, 1, 10, 100, 1000],
                'gamma': ['scale', 'auto'] + [10**i for i in range(-4, 1)],
                'kernel': ['rbf', 'poly', 'sigmoid']
            }
        }
        
        if XGBOOST_AVAILABLE:
            param_distributions['XGBoost'] = {
                'n_estimators': [50, 100, 200, 300],
                'max_depth': [3, 4, 5, 6, 7],
                'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
                'subsample': [0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
            }
        
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42)
        }
        
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
        
        random_results = {}
        
        for name, model in models.items():
            print(f"\nTuning {name}...")
            
            # Use scaled data for SVM, original for tree-based models
            X_train_use = self.X_train_scaled if name == 'SVM' else self.X_train
            X_test_use = self.X_test_scaled if name == 'SVM' else self.X_test
            
            # Random Search
            random_search = RandomizedSearchCV(
                model,
                param_distributions[name],
                n_iter=50,  # Number of parameter settings sampled
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                random_state=42,
                verbose=1
            )
            
            random_search.fit(X_train_use, self.y_train)
            
            # Best model performance
            best_model = random_search.best_estimator_
            train_score = best_model.score(X_train_use, self.y_train)
            test_score = best_model.score(X_test_use, self.y_test)
            
            random_results[name] = {
                'best_params': random_search.best_params_,
                'best_cv_score': random_search.best_score_,
                'train_score': train_score,
                'test_score': test_score,
                'model': best_model
            }
            
            print(f"  Best parameters: {random_search.best_params_}")
            print(f"  Best CV score: {random_search.best_score_:.4f}")
            print(f"  Train score: {train_score:.4f}")
            print(f"  Test score: {test_score:.4f}")
        
        self.results['random_search'] = random_results
        return random_results  
  def bayesian_optimization_tuning(self):
        """Perform Bayesian Optimization hyperparameter tuning"""
        if not BAYESIAN_AVAILABLE:
            print("\nBayesian Optimization skipped - scikit-optimize not available")
            return {}
            
        print("\n" + "="*50)
        print("BAYESIAN OPTIMIZATION HYPERPARAMETER TUNING")
        print("="*50)
        
        # Define search spaces for Bayesian optimization
        search_spaces = {
            'Random Forest': {
                'n_estimators': Integer(10, 300),
                'max_depth': Integer(3, 20),
                'min_samples_split': Integer(2, 20),
                'min_samples_leaf': Integer(1, 10),
                'max_features': ['auto', 'sqrt', 'log2']
            },
            'SVM': {
                'C': Real(0.01, 1000, prior='log-uniform'),
                'gamma': Real(1e-6, 1e-1, prior='log-uniform'),
                'kernel': ['rbf', 'poly', 'sigmoid']
            }
        }
        
        if XGBOOST_AVAILABLE:
            search_spaces['XGBoost'] = {
                'n_estimators': Integer(50, 300),
                'max_depth': Integer(3, 10),
                'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
                'subsample': Real(0.6, 1.0),
                'colsample_bytree': Real(0.6, 1.0)
            }
        
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42)
        }
        
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
        
        bayes_results = {}
        
        for name, model in models.items():
            print(f"\nTuning {name}...")
            
            # Use scaled data for SVM, original for tree-based models
            X_train_use = self.X_train_scaled if name == 'SVM' else self.X_train
            X_test_use = self.X_test_scaled if name == 'SVM' else self.X_test
            
            # Bayesian Search
            bayes_search = BayesSearchCV(
                model,
                search_spaces[name],
                n_iter=30,  # Number of parameter settings sampled
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                random_state=42,
                verbose=1
            )
            
            bayes_search.fit(X_train_use, self.y_train)
            
            # Best model performance
            best_model = bayes_search.best_estimator_
            train_score = best_model.score(X_train_use, self.y_train)
            test_score = best_model.score(X_test_use, self.y_test)
            
            bayes_results[name] = {
                'best_params': bayes_search.best_params_,
                'best_cv_score': bayes_search.best_score_,
                'train_score': train_score,
                'test_score': test_score,
                'model': best_model
            }
            
            print(f"  Best parameters: {bayes_search.best_params_}")
            print(f"  Best CV score: {bayes_search.best_score_:.4f}")
            print(f"  Train score: {train_score:.4f}")
            print(f"  Test score: {test_score:.4f}")
        
        self.results['bayesian_optimization'] = bayes_results
        return bayes_results
    
    def compare_results(self):
        """Compare results from different tuning methods"""
        print("\n" + "="*60)
        print("COMPARISON OF HYPERPARAMETER TUNING METHODS")
        print("="*60)
        
        # Create comparison DataFrame
        comparison_data = []
        
        for method_name, method_results in self.results.items():
            if method_name == 'baseline':
                for model_name, scores in method_results.items():
                    comparison_data.append({
                        'Method': 'Baseline',
                        'Model': model_name,
                        'CV Score': scores['cv_mean'],
                        'Test Score': scores['test_score'],
                        'Train Score': scores['train_score']
                    })
            else:
                for model_name, scores in method_results.items():
                    comparison_data.append({
                        'Method': method_name.replace('_', ' ').title(),
                        'Model': model_name,
                        'CV Score': scores['best_cv_score'],
                        'Test Score': scores['test_score'],
                        'Train Score': scores['train_score']
                    })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Display results
        print("\nDetailed Results:")
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Find best performing models
        print("\n" + "="*40)
        print("BEST PERFORMING MODELS")
        print("="*40)
        
        for model in comparison_df['Model'].unique():
            model_data = comparison_df[comparison_df['Model'] == model]
            best_idx = model_data['Test Score'].idxmax()
            best_result = model_data.loc[best_idx]
            
            print(f"\n{model}:")
            print(f"  Best Method: {best_result['Method']}")
            print(f"  Test Score: {best_result['Test Score']:.4f}")
            print(f"  CV Score: {best_result['CV Score']:.4f}")
        
        return comparison_df
    
    def visualize_results(self):
        """Create visualizations of the tuning results"""
        print("\nCreating visualizations...")
        
        # Prepare data for visualization
        plot_data = []
        for method_name, method_results in self.results.items():
            if method_name == 'baseline':
                for model_name, scores in method_results.items():
                    plot_data.append({
                        'Method': 'Baseline',
                        'Model': model_name,
                        'CV_Score': scores['cv_mean'],
                        'Test_Score': scores['test_score']
                    })
            else:
                for model_name, scores in method_results.items():
                    plot_data.append({
                        'Method': method_name.replace('_', ' ').title(),
                        'Model': model_name,
                        'CV_Score': scores['best_cv_score'],
                        'Test_Score': scores['test_score']
                    })
        
        plot_df = pd.DataFrame(plot_data)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Hyperparameter Tuning Results Comparison', fontsize=16)
        
        # 1. CV Scores comparison
        pivot_cv = plot_df.pivot(index='Model', columns='Method', values='CV_Score')
        pivot_cv.plot(kind='bar', ax=axes[0,0], title='Cross-Validation Scores')
        axes[0,0].set_ylabel('CV Score')
        axes[0,0].legend(title='Method')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # 2. Test Scores comparison
        pivot_test = plot_df.pivot(index='Model', columns='Method', values='Test_Score')
        pivot_test.plot(kind='bar', ax=axes[0,1], title='Test Scores')
        axes[0,1].set_ylabel('Test Score')
        axes[0,1].legend(title='Method')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # 3. Heatmap of test scores
        sns.heatmap(pivot_test, annot=True, fmt='.4f', cmap='YlOrRd', ax=axes[1,0])
        axes[1,0].set_title('Test Scores Heatmap')
        
        # 4. Dataset visualization
        # Use first two principal components for visualization
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(self.X_train)
        
        scatter = axes[1,1].scatter(X_pca[:, 0], X_pca[:, 1], c=self.y_train, cmap='viridis')
        axes[1,1].set_title('Dataset Visualization (PCA)')
        axes[1,1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        axes[1,1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.colorbar(scatter, ax=axes[1,1])
        
        plt.tight_layout()
        plt.savefig('Hyperparameter_tuning_Task_5/tuning_results_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualization saved as 'tuning_results_comparison.png'")
    
    def generate_detailed_report(self):
        """Generate a detailed report of the best model"""
        print("\n" + "="*60)
        print("DETAILED ANALYSIS OF BEST MODEL")
        print("="*60)
        
        # Find overall best model
        best_score = 0
        best_model_info = None
        
        for method_name, method_results in self.results.items():
            if method_name == 'baseline':
                continue
            for model_name, scores in method_results.items():
                if scores['test_score'] > best_score:
                    best_score = scores['test_score']
                    best_model_info = (method_name, model_name, scores)
        
        if best_model_info:
            method, model_name, scores = best_model_info
            best_model = scores['model']
            
            print(f"Best Model: {model_name}")
            print(f"Best Method: {method.replace('_', ' ').title()}")
            print(f"Best Parameters: {scores['best_params']}")
            print(f"Test Accuracy: {scores['test_score']:.4f}")
            
            # Use appropriate data for prediction
            X_test_use = self.X_test_scaled if model_name == 'SVM' else self.X_test
            
            # Detailed classification report
            y_pred = best_model.predict(X_test_use)
            print(f"\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - Best {model_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.savefig('Hyperparameter_tuning_Task_5/best_model_confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Feature importance (if available)
            if hasattr(best_model, 'feature_importances_'):
                feature_importance = pd.DataFrame({
                    'feature': self.df.columns[:-1],  # Exclude target column
                    'importance': best_model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                plt.figure(figsize=(10, 8))
                sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
                plt.title(f'Top 10 Feature Importances - Best {model_name}')
                plt.xlabel('Importance')
                plt.tight_layout()
                plt.savefig('Hyperparameter_tuning_Task_5/feature_importance.png', dpi=300, bbox_inches='tight')
                plt.show()
                
                print(f"\nTop 10 Most Important Features:")
                print(feature_importance.head(10).to_string(index=False))
        
        return best_model_infodef ma
in():
    """Main function to run the hyperparameter tuning experiment"""
    print("="*60)
    print("HYPERPARAMETER TUNING COMPREHENSIVE EXPERIMENT")
    print("="*60)
    print("Dataset: Wine Recognition Dataset")
    print("Models: Random Forest, SVM, XGBoost (if available)")
    print("Methods: Grid Search, Random Search, Bayesian Optimization")
    print("="*60)
    
    # Initialize tuner
    tuner = HyperparameterTuner()
    
    # Load and prepare data
    tuner.load_and_prepare_data()
    
    # Run baseline models
    tuner.baseline_models()
    
    # Run different tuning methods
    tuner.grid_search_tuning()
    tuner.random_search_tuning()
    tuner.bayesian_optimization_tuning()
    
    # Compare results
    comparison_df = tuner.compare_results()
    
    # Create visualizations
    tuner.visualize_results()
    
    # Generate detailed report
    best_model_info = tuner.generate_detailed_report()
    
    # Save results to CSV
    comparison_df.to_csv('Hyperparameter_tuning_Task_5/tuning_results.csv', index=False)
    print(f"\nResults saved to 'tuning_results.csv'")
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Files generated:")
    print("- tuning_results.csv: Detailed comparison results")
    print("- tuning_results_comparison.png: Visualization of results")
    print("- best_model_confusion_matrix.png: Confusion matrix of best model")
    print("- feature_importance.png: Feature importance plot (if applicable)")
    
    return tuner, comparison_df, best_model_info

if __name__ == "__main__":
    # Run the experiment
    tuner, results, best_model = main()