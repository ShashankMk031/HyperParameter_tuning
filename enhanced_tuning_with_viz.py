"""
Enhanced Hyperparameter Tuning with Comprehensive Data Visualization
===================================================================

This script demonstrates hyperparameter tuning with extensive visualizations
including dataset exploration, model comparison, and performance analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, validation_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class EnhancedHyperparameterTuner:
    """Enhanced hyperparameter tuning with comprehensive visualizations"""
    
    def __init__(self):
        self.results = {}
        self.wine_data = None
        self.feature_names = None
        self.target_names = None
        
    def load_and_explore_data(self):
        """Load data and create comprehensive exploratory visualizations"""
        print("="*60)
        print("DATA LOADING AND EXPLORATION")
        print("="*60)
        
        # Load wine dataset
        wine = load_wine()
        X, y = wine.data, wine.target
        self.feature_names = wine.feature_names
        self.target_names = wine.target_names
        
        # Create DataFrame
        self.wine_data = pd.DataFrame(X, columns=self.feature_names)
        self.wine_data['target'] = y
        self.wine_data['target_name'] = [self.target_names[i] for i in y]
        
        print(f"Dataset shape: {X.shape}")
        print(f"Features: {len(self.feature_names)}")
        print(f"Classes: {len(self.target_names)}")
        print(f"Class distribution: {dict(zip(self.target_names, np.bincount(y)))}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.X_train, self.X_test = X_train, X_test
        self.X_train_scaled, self.X_test_scaled = X_train_scaled, X_test_scaled
        self.y_train, self.y_test = y_train, y_test
        
        # Create comprehensive data visualizations
        self.create_data_exploration_plots()
        
        return X_train, X_test, y_train, y_test
    
    def create_data_exploration_plots(self):
        """Create comprehensive data exploration visualizations"""
        print("\nCreating data exploration visualizations...")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Class distribution
        plt.subplot(3, 4, 1)
        class_counts = self.wine_data['target_name'].value_counts()
        plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%')
        plt.title('Class Distribution')
        
        # 2. Feature correlation heatmap
        plt.subplot(3, 4, 2)
        corr_matrix = self.wine_data.iloc[:, :-2].corr()  # Exclude target columns
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        
        # 3. PCA visualization
        plt.subplot(3, 4, 3)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(self.wine_data.iloc[:, :-2])
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=self.wine_data['target'], cmap='viridis')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.title('PCA Visualization')
        plt.colorbar(scatter)
        
        # 4. Feature importance (using a quick Random Forest)
        plt.subplot(3, 4, 4)
        rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_temp.fit(self.X_train, self.y_train)
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': rf_temp.feature_importances_
        }).sort_values('importance', ascending=True)
        
        plt.barh(range(len(feature_importance)), feature_importance['importance'])
        plt.yticks(range(len(feature_importance)), feature_importance['feature'])
        plt.xlabel('Importance')
        plt.title('Feature Importance (Random Forest)')
        
        # 5-8. Distribution of top 4 features by class
        top_features = feature_importance.tail(4)['feature'].values
        for i, feature in enumerate(top_features):
            plt.subplot(3, 4, 5 + i)
            for target_name in self.target_names:
                data = self.wine_data[self.wine_data['target_name'] == target_name][feature]
                plt.hist(data, alpha=0.7, label=target_name, bins=15)
            plt.xlabel(feature)
            plt.ylabel('Frequency')
            plt.title(f'{feature} Distribution')
            plt.legend()
        
        # 9. Explained variance by PCA components
        plt.subplot(3, 4, 9)
        pca_full = PCA()
        pca_full.fit(self.wine_data.iloc[:, :-2])
        cumsum_var = np.cumsum(pca_full.explained_variance_ratio_)
        plt.plot(range(1, len(cumsum_var) + 1), cumsum_var, 'bo-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('PCA Explained Variance')
        plt.grid(True)
        
        # 10. Box plot of scaled features
        plt.subplot(3, 4, 10)
        scaled_data = pd.DataFrame(self.scaler.fit_transform(self.wine_data.iloc[:, :-2]), 
                                 columns=self.feature_names)
        plt.boxplot([scaled_data[col] for col in scaled_data.columns[:6]], 
                   labels=[col[:10] for col in scaled_data.columns[:6]])
        plt.xticks(rotation=45)
        plt.ylabel('Scaled Values')
        plt.title('Feature Scaling (First 6 Features)')
        
        # 11. Class separation visualization (first 2 features)
        plt.subplot(3, 4, 11)
        for i, target_name in enumerate(self.target_names):
            mask = self.wine_data['target'] == i
            plt.scatter(self.wine_data[mask].iloc[:, 0], 
                       self.wine_data[mask].iloc[:, 1], 
                       label=target_name, alpha=0.7)
        plt.xlabel(self.feature_names[0])
        plt.ylabel(self.feature_names[1])
        plt.title('Class Separation (First 2 Features)')
        plt.legend()
        
        # 12. Feature statistics summary
        plt.subplot(3, 4, 12)
        stats_data = self.wine_data.groupby('target_name').agg({
            self.feature_names[0]: 'mean',
            self.feature_names[1]: 'mean',
            self.feature_names[2]: 'mean'
        })
        stats_data.plot(kind='bar', ax=plt.gca())
        plt.title('Mean Values by Class (First 3 Features)')
        plt.xticks(rotation=45)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig('data_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Data exploration plots saved as 'data_exploration.png'")
    
    def baseline_models_with_viz(self):
        """Train baseline models and visualize performance"""
        print("\n" + "="*50)
        print("BASELINE MODELS WITH VISUALIZATION")
        print("="*50)
        
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True)  # Enable probability for ROC curves
        }
        
        baseline_results = {}
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Baseline Models Performance Analysis', fontsize=16)
        
        for idx, (name, model) in enumerate(models.items()):
            # Use appropriate data
            X_train_use = self.X_train_scaled if name == 'SVM' else self.X_train
            X_test_use = self.X_test_scaled if name == 'SVM' else self.X_test
            
            # Train model
            model.fit(X_train_use, self.y_train)
            train_score = model.score(X_train_use, self.y_train)
            test_score = model.score(X_test_use, self.y_test)
            
            # Predictions
            y_pred = model.predict(X_test_use)
            
            baseline_results[name] = {
                'train_score': train_score,
                'test_score': test_score,
                'model': model
            }
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx, 0])
            axes[idx, 0].set_title(f'{name} - Confusion Matrix')
            axes[idx, 0].set_xlabel('Predicted')
            axes[idx, 0].set_ylabel('Actual')
            
            # Performance bars
            scores = [train_score, test_score]
            axes[idx, 1].bar(['Train', 'Test'], scores, color=['skyblue', 'lightcoral'])
            axes[idx, 1].set_ylim(0, 1.1)
            axes[idx, 1].set_title(f'{name} - Train vs Test Accuracy')
            axes[idx, 1].set_ylabel('Accuracy')
            
            # Add score labels on bars
            for i, score in enumerate(scores):
                axes[idx, 1].text(i, score + 0.01, f'{score:.3f}', ha='center')
            
            # Feature importance or decision boundary
            if hasattr(model, 'feature_importances_'):
                # Feature importance for Random Forest
                importance_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=True).tail(10)
                
                axes[idx, 2].barh(range(len(importance_df)), importance_df['importance'])
                axes[idx, 2].set_yticks(range(len(importance_df)))
                axes[idx, 2].set_yticklabels([f[:15] for f in importance_df['feature']])
                axes[idx, 2].set_title(f'{name} - Top 10 Feature Importance')
                axes[idx, 2].set_xlabel('Importance')
            else:
                # For SVM, show class probabilities distribution
                y_proba = model.predict_proba(X_test_use)
                for class_idx in range(len(self.target_names)):
                    axes[idx, 2].hist(y_proba[:, class_idx], alpha=0.7, 
                                    label=f'Class {self.target_names[class_idx]}', bins=15)
                axes[idx, 2].set_title(f'{name} - Prediction Probabilities')
                axes[idx, 2].set_xlabel('Probability')
                axes[idx, 2].set_ylabel('Frequency')
                axes[idx, 2].legend()
            
            print(f"\n{name}:")
            print(f"  Train Score: {train_score:.4f}")
            print(f"  Test Score: {test_score:.4f}")
        
        plt.tight_layout()
        plt.savefig('baseline_models_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        self.results['baseline'] = baseline_results
        print("Baseline analysis saved as 'baseline_models_analysis.png'")
        return baseline_results
    
    def hyperparameter_tuning_with_viz(self):
        """Perform hyperparameter tuning with detailed visualizations"""
        print("\n" + "="*50)
        print("HYPERPARAMETER TUNING WITH VISUALIZATION")
        print("="*50)
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7, None],
                'min_samples_split': [2, 5, 10]
            },
            'SVM': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'poly']
            }
        }
        
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True)
        }
        
        tuning_results = {}
        
        # Create validation curves for key parameters
        self.create_validation_curves()
        
        for name, model in models.items():
            print(f"\nTuning {name}...")
            
            # Use appropriate data
            X_train_use = self.X_train_scaled if name == 'SVM' else self.X_train
            X_test_use = self.X_test_scaled if name == 'SVM' else self.X_test
            
            # Grid Search
            grid_search = GridSearchCV(
                model, param_grids[name], cv=5, scoring='accuracy', n_jobs=-1
            )
            grid_search.fit(X_train_use, self.y_train)
            
            # Random Search
            random_search = RandomizedSearchCV(
                model, param_grids[name], n_iter=20, cv=5, 
                scoring='accuracy', n_jobs=-1, random_state=42
            )
            random_search.fit(X_train_use, self.y_train)
            
            # Store results
            tuning_results[name] = {
                'grid_search': {
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_,
                    'test_score': grid_search.score(X_test_use, self.y_test),
                    'model': grid_search.best_estimator_
                },
                'random_search': {
                    'best_params': random_search.best_params_,
                    'best_score': random_search.best_score_,
                    'test_score': random_search.score(X_test_use, self.y_test),
                    'model': random_search.best_estimator_
                }
            }
            
            print(f"  Grid Search - Best CV: {grid_search.best_score_:.4f}, Test: {grid_search.score(X_test_use, self.y_test):.4f}")
            print(f"  Random Search - Best CV: {random_search.best_score_:.4f}, Test: {random_search.score(X_test_use, self.y_test):.4f}")
        
        self.results['tuning'] = tuning_results
        
        # Create comprehensive comparison visualization
        self.create_tuning_comparison_plots()
        
        return tuning_results
    
    def create_validation_curves(self):
        """Create validation curves for key hyperparameters"""
        print("Creating validation curves...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Validation Curves for Key Hyperparameters', fontsize=16)
        
        # Random Forest - n_estimators
        param_range = [10, 50, 100, 200, 300]
        train_scores, val_scores = validation_curve(
            RandomForestClassifier(random_state=42), self.X_train, self.y_train,
            param_name='n_estimators', param_range=param_range, cv=5, n_jobs=-1
        )
        
        axes[0, 0].plot(param_range, np.mean(train_scores, axis=1), 'o-', label='Training')
        axes[0, 0].plot(param_range, np.mean(val_scores, axis=1), 'o-', label='Validation')
        axes[0, 0].fill_between(param_range, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                               np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1)
        axes[0, 0].fill_between(param_range, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                               np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1)
        axes[0, 0].set_xlabel('n_estimators')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Random Forest - n_estimators')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Random Forest - max_depth
        param_range = [3, 5, 7, 10, 15]
        train_scores, val_scores = validation_curve(
            RandomForestClassifier(random_state=42), self.X_train, self.y_train,
            param_name='max_depth', param_range=param_range, cv=5, n_jobs=-1
        )
        
        axes[0, 1].plot(param_range, np.mean(train_scores, axis=1), 'o-', label='Training')
        axes[0, 1].plot(param_range, np.mean(val_scores, axis=1), 'o-', label='Validation')
        axes[0, 1].fill_between(param_range, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                               np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1)
        axes[0, 1].fill_between(param_range, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                               np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1)
        axes[0, 1].set_xlabel('max_depth')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Random Forest - max_depth')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # SVM - C parameter
        param_range = [0.01, 0.1, 1, 10, 100]
        train_scores, val_scores = validation_curve(
            SVC(random_state=42), self.X_train_scaled, self.y_train,
            param_name='C', param_range=param_range, cv=5, n_jobs=-1
        )
        
        axes[1, 0].semilogx(param_range, np.mean(train_scores, axis=1), 'o-', label='Training')
        axes[1, 0].semilogx(param_range, np.mean(val_scores, axis=1), 'o-', label='Validation')
        axes[1, 0].fill_between(param_range, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                               np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1)
        axes[1, 0].fill_between(param_range, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                               np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1)
        axes[1, 0].set_xlabel('C (log scale)')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('SVM - C Parameter')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # SVM - gamma parameter
        param_range = [0.001, 0.01, 0.1, 1, 10]
        train_scores, val_scores = validation_curve(
            SVC(random_state=42), self.X_train_scaled, self.y_train,
            param_name='gamma', param_range=param_range, cv=5, n_jobs=-1
        )
        
        axes[1, 1].semilogx(param_range, np.mean(train_scores, axis=1), 'o-', label='Training')
        axes[1, 1].semilogx(param_range, np.mean(val_scores, axis=1), 'o-', label='Validation')
        axes[1, 1].fill_between(param_range, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                               np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1)
        axes[1, 1].fill_between(param_range, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                               np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1)
        axes[1, 1].set_xlabel('gamma (log scale)')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('SVM - gamma Parameter')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('validation_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Validation curves saved as 'validation_curves.png'")
    
    def create_tuning_comparison_plots(self):
        """Create comprehensive comparison plots for tuning results"""
        print("Creating tuning comparison visualizations...")
        
        # Prepare data for comparison
        comparison_data = []
        
        # Add baseline results
        for model_name, scores in self.results['baseline'].items():
            comparison_data.append({
                'Model': model_name,
                'Method': 'Baseline',
                'Test_Score': scores['test_score'],
                'Train_Score': scores['train_score']
            })
        
        # Add tuning results
        for model_name, methods in self.results['tuning'].items():
            for method_name, scores in methods.items():
                comparison_data.append({
                    'Model': model_name,
                    'Method': method_name.replace('_', ' ').title(),
                    'Test_Score': scores['test_score'],
                    'CV_Score': scores['best_score']
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Hyperparameter Tuning Results Comparison', fontsize=16)
        
        # 1. Test scores comparison
        pivot_test = comparison_df.pivot(index='Model', columns='Method', values='Test_Score')
        pivot_test.plot(kind='bar', ax=axes[0, 0], title='Test Scores Comparison')
        axes[0, 0].set_ylabel('Test Accuracy')
        axes[0, 0].legend(title='Method')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Heatmap of test scores
        sns.heatmap(pivot_test, annot=True, fmt='.4f', cmap='YlOrRd', ax=axes[0, 1])
        axes[0, 1].set_title('Test Scores Heatmap')
        
        # 3. Best parameters visualization for Random Forest
        rf_params = self.results['tuning']['Random Forest']['grid_search']['best_params']
        param_names = list(rf_params.keys())
        param_values = [str(v) for v in rf_params.values()]
        
        axes[0, 2].bar(param_names, [1]*len(param_names))  # Just for visualization
        axes[0, 2].set_title('Random Forest - Best Parameters')
        axes[0, 2].set_ylabel('Parameter Selected')
        
        # Add parameter values as text
        for i, (name, value) in enumerate(zip(param_names, param_values)):
            axes[0, 2].text(i, 0.5, value, ha='center', va='center', fontweight='bold')
        
        # 4. Model performance improvement
        improvements = {}
        for model_name in ['Random Forest', 'SVM']:
            baseline_score = self.results['baseline'][model_name]['test_score']
            grid_score = self.results['tuning'][model_name]['grid_search']['test_score']
            random_score = self.results['tuning'][model_name]['random_search']['test_score']
            
            improvements[model_name] = {
                'Grid Search': grid_score - baseline_score,
                'Random Search': random_score - baseline_score
            }
        
        improvement_df = pd.DataFrame(improvements).T
        improvement_df.plot(kind='bar', ax=axes[1, 0], title='Performance Improvement over Baseline')
        axes[1, 0].set_ylabel('Accuracy Improvement')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Cross-validation vs Test score comparison
        cv_test_data = []
        for model_name, methods in self.results['tuning'].items():
            for method_name, scores in methods.items():
                cv_test_data.append({
                    'Model_Method': f"{model_name}\n({method_name.replace('_', ' ').title()})",
                    'CV_Score': scores['best_score'],
                    'Test_Score': scores['test_score']
                })
        
        cv_test_df = pd.DataFrame(cv_test_data)
        x_pos = range(len(cv_test_df))
        width = 0.35
        
        axes[1, 1].bar([x - width/2 for x in x_pos], cv_test_df['CV_Score'], 
                      width, label='CV Score', alpha=0.8)
        axes[1, 1].bar([x + width/2 for x in x_pos], cv_test_df['Test_Score'], 
                      width, label='Test Score', alpha=0.8)
        axes[1, 1].set_xlabel('Model and Method')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Cross-Validation vs Test Scores')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(cv_test_df['Model_Method'], rotation=45, ha='right')
        axes[1, 1].legend()
        
        # 6. Final model comparison summary
        best_models = {}
        for model_name, methods in self.results['tuning'].items():
            best_score = 0
            best_method = None
            for method_name, scores in methods.items():
                if scores['test_score'] > best_score:
                    best_score = scores['test_score']
                    best_method = method_name
            best_models[model_name] = {'method': best_method, 'score': best_score}
        
        model_names = list(best_models.keys())
        scores = [best_models[model]['score'] for model in model_names]
        methods = [best_models[model]['method'].replace('_', ' ').title() for model in model_names]
        
        bars = axes[1, 2].bar(model_names, scores, color=['skyblue', 'lightcoral'])
        axes[1, 2].set_ylabel('Best Test Accuracy')
        axes[1, 2].set_title('Best Model Performance')
        axes[1, 2].set_ylim(0.9, 1.01)
        
        # Add method labels on bars
        for bar, method, score in zip(bars, methods, scores):
            axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                           f'{method}\n{score:.4f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('comprehensive_tuning_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Comprehensive comparison saved as 'comprehensive_tuning_comparison.png'")
        
        return comparison_df
    
    def generate_final_report(self):
        """Generate final comprehensive report"""
        print("\n" + "="*60)
        print("FINAL COMPREHENSIVE REPORT")
        print("="*60)
        
        # Find best overall model
        best_score = 0
        best_model_info = None
        
        for model_name, methods in self.results['tuning'].items():
            for method_name, scores in methods.items():
                if scores['test_score'] > best_score:
                    best_score = scores['test_score']
                    best_model_info = (model_name, method_name, scores)
        
        if best_model_info:
            model_name, method_name, scores = best_model_info
            best_model = scores['model']
            
            print(f"🏆 BEST MODEL FOUND:")
            print(f"   Model: {model_name}")
            print(f"   Method: {method_name.replace('_', ' ').title()}")
            print(f"   Best Parameters: {scores['best_params']}")
            print(f"   Cross-Validation Score: {scores['best_score']:.4f}")
            print(f"   Test Accuracy: {scores['test_score']:.4f}")
            
            # Use appropriate test data
            X_test_use = self.X_test_scaled if model_name == 'SVM' else self.X_test
            y_pred = best_model.predict(X_test_use)
            
            print(f"\n📊 DETAILED CLASSIFICATION REPORT:")
            print(classification_report(self.y_test, y_pred, target_names=self.target_names))
            
            # Create final model analysis plot
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            fig.suptitle(f'Best Model Analysis: {model_name} ({method_name.replace("_", " ").title()})', fontsize=16)
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                       xticklabels=self.target_names, yticklabels=self.target_names)
            axes[0].set_title('Confusion Matrix')
            axes[0].set_xlabel('Predicted')
            axes[0].set_ylabel('Actual')
            
            # Performance comparison
            baseline_score = self.results['baseline'][model_name]['test_score']
            improvement = scores['test_score'] - baseline_score
            
            performance_data = ['Baseline', 'Tuned']
            performance_scores = [baseline_score, scores['test_score']]
            bars = axes[1].bar(performance_data, performance_scores, color=['lightcoral', 'lightgreen'])
            axes[1].set_ylabel('Test Accuracy')
            axes[1].set_title(f'Performance Improvement: +{improvement:.4f}')
            axes[1].set_ylim(0.9, 1.01)
            
            # Add score labels
            for bar, score in zip(bars, performance_scores):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                           f'{score:.4f}', ha='center', va='bottom')
            
            # Feature importance or model-specific visualization
            if hasattr(best_model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': best_model.feature_importances_
                }).sort_values('importance', ascending=True).tail(10)
                
                axes[2].barh(range(len(importance_df)), importance_df['importance'])
                axes[2].set_yticks(range(len(importance_df)))
                axes[2].set_yticklabels([f[:20] for f in importance_df['feature']])
                axes[2].set_title('Top 10 Feature Importance')
                axes[2].set_xlabel('Importance')
            else:
                # For SVM, show support vectors info
                axes[2].text(0.5, 0.5, f'Support Vectors: {best_model.n_support_}\n'
                                      f'Total: {sum(best_model.n_support_)}\n'
                                      f'Kernel: {best_model.kernel}\n'
                                      f'C: {best_model.C}\n'
                                      f'Gamma: {best_model.gamma}',
                           ha='center', va='center', transform=axes[2].transAxes,
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
                axes[2].set_title('SVM Model Details')
                axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig('final_best_model_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"\n📈 SUMMARY STATISTICS:")
            print(f"   Total models tested: {len(self.results['baseline']) + sum(len(methods) for methods in self.results['tuning'].values())}")
            print(f"   Best improvement over baseline: +{improvement:.4f}")
            print(f"   Perfect classification achieved: {'Yes' if scores['test_score'] == 1.0 else 'No'}")
            
            print(f"\n💾 FILES GENERATED:")
            print(f"   - data_exploration.png: Dataset analysis")
            print(f"   - baseline_models_analysis.png: Baseline model comparison")
            print(f"   - validation_curves.png: Hyperparameter validation curves")
            print(f"   - comprehensive_tuning_comparison.png: Complete results comparison")
            print(f"   - final_best_model_analysis.png: Best model detailed analysis")
            
        return best_model_info

def main():
    """Main function to run enhanced hyperparameter tuning with visualizations"""
    print("="*70)
    print("ENHANCED HYPERPARAMETER TUNING WITH COMPREHENSIVE VISUALIZATION")
    print("="*70)
    print("🍷 Dataset: Wine Recognition Dataset")
    print("🤖 Models: Random Forest, SVM")
    print("🔧 Methods: Grid Search, Random Search")
    print("📊 Features: Extensive data visualization and analysis")
    print("="*70)
    
    # Initialize enhanced tuner
    tuner = EnhancedHyperparameterTuner()
    
    # Load data and create exploration plots
    tuner.load_and_explore_data()
    
    # Run baseline models with visualization
    tuner.baseline_models_with_viz()
    
    # Perform hyperparameter tuning with visualization
    tuner.hyperparameter_tuning_with_viz()
    
    # Generate final comprehensive report
    best_model_info = tuner.generate_final_report()
    
    print("\n" + "="*70)
    print("ENHANCED HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    return tuner, best_model_info

if __name__ == "__main__":
    tuner, best_model = main()