# Hyperparameter Tuning Project

This project demonstrates comprehensive hyperparameter tuning techniques using machine learning models on the Wine Recognition dataset.

##  Objective

Train machine learning models and optimize their hyperparameters to achieve maximum accuracy using various tuning methods:
- Grid Search
- Random Search  
- Bayesian Optimization (optional)

## Dataset

**Wine Recognition Dataset** (from sklearn.datasets)
- **Problem Type**: Multi-class classification
- **Classes**: 3 wine types
- **Features**: 13 chemical properties
- **Samples**: 178 total samples
- **Target**: Wine class (0, 1, 2)

##  Models Used

1. **Random Forest Classifier**
   - Tree-based ensemble method
   - Good baseline performance
   - Feature importance available

2. **Support Vector Machine (SVM)**
   - Kernel-based classifier
   - Requires feature scaling
   - Multiple kernel options

3. **XGBoost Classifier** (optional)
   - Gradient boosting method
   - High performance potential
   - Many hyperparameters to tune

##  Hyperparameter Tuning Methods

### 1. Grid Search
- **Method**: Exhaustive search over parameter grid
- **Pros**: Guaranteed to find best combination in grid
- **Cons**: Computationally expensive, limited by grid size
- **Use Case**: Small parameter spaces, thorough exploration

### 2. Random Search
- **Method**: Random sampling from parameter distributions
- **Pros**: More efficient than grid search, explores wider space
- **Cons**: May miss optimal combinations
- **Use Case**: Large parameter spaces, time constraints

### 3. Bayesian Optimization
- **Method**: Uses probabilistic model to guide search
- **Pros**: Most efficient, learns from previous evaluations
- **Cons**: Requires additional library (scikit-optimize)
- **Use Case**: Expensive evaluations, complex parameter spaces

## Project Structure

```
Hyperparameter_tuning_Task_5/
├── hyperparameter_tuning.py    # Main comprehensive implementation
├── simple_demo.py              # Simplified version (basic sklearn only)
├── requirements.txt            # Required packages
├── README.md                   
├── tuning_results.csv          # Results comparison (generated)
├── tuning_results_comparison.png # Visualization (generated)
├── best_model_confusion_matrix.png # Best model analysis (generated)
└── feature_importance.png      # Feature importance plot (generated)
```

##  Quick Start

### Option 1: Simple Demo (Recommended for beginners)

```bash
# Run the simplified version with basic sklearn
python simple_demo.py
```

This version only requires basic scikit-learn and demonstrates core concepts.

### Option 2: Full Implementation

```bash
# Install all dependencies
pip install -r requirements.txt

# Run comprehensive hyperparameter tuning
python hyperparameter_tuning.py
```

##  Installation

### Basic Requirements (for simple_demo.py)
```bash
pip install numpy pandas matplotlib scikit-learn
```

### Full Requirements (for hyperparameter_tuning.py)
```bash
pip install -r requirements.txt
```

**Note**: If scikit-optimize or xgboost are not available, the script will skip those methods and continue with available ones.

##  Expected Results

The project will generate:

1. **Performance Comparison**: Baseline vs tuned models
2. **Method Comparison**: Grid Search vs Random Search vs Bayesian Optimization
3. **Visualizations**: 
   - Accuracy comparisons
   - Confusion matrices
   - Feature importance plots
4. **Detailed Reports**: Best model analysis and parameters

### Typical Performance Improvements:
- **Random Forest**: 5-10% accuracy improvement
- **SVM**: 10-15% accuracy improvement  
- **XGBoost**: 3-8% accuracy improvement

## Key Hyperparameters Tuned

### Random Forest
- `n_estimators`: Number of trees (50-300)
- `max_depth`: Maximum tree depth (3-20)
- `min_samples_split`: Minimum samples to split (2-20)
- `min_samples_leaf`: Minimum samples in leaf (1-10)
- `max_features`: Features to consider for splits

### SVM
- `C`: Regularization parameter (0.01-1000)
- `gamma`: Kernel coefficient (1e-6 to 1e-1)
- `kernel`: Kernel type (rbf, poly, sigmoid)

### XGBoost
- `n_estimators`: Number of boosting rounds (50-300)
- `max_depth`: Maximum tree depth (3-10)
- `learning_rate`: Step size shrinkage (0.01-0.3)
- `subsample`: Subsample ratio (0.6-1.0)
- `colsample_bytree`: Feature subsample ratio (0.6-1.0)

##  Understanding the Results

### Metrics Explained:
- **CV Score**: Cross-validation accuracy (5-fold)
- **Train Score**: Accuracy on training data
- **Test Score**: Accuracy on held-out test data

### What to Look For:
- **Overfitting**: Large gap between train and test scores
- **Underfitting**: Low scores across all metrics
- **Good Fit**: High test score with reasonable train-test gap

##  Learning Outcomes

After running this project, you'll understand:

1. **Hyperparameter Importance**: How parameters affect model performance
2. **Tuning Methods**: Trade-offs between different optimization approaches
3. **Model Comparison**: Strengths and weaknesses of different algorithms
4. **Evaluation Metrics**: Proper model evaluation and validation
5. **Practical Implementation**: Real-world hyperparameter tuning workflow

##  Customization

### Using Your Own Dataset:
1. Replace the `load_and_prepare_data()` method
2. Adjust parameter grids for your problem
3. Modify evaluation metrics if needed

### Adding New Models:
1. Define the model in the models dictionary
2. Add corresponding parameter grid/distribution
3. Update visualization and reporting functions

### Extending Tuning Methods:
- Add Optuna for advanced Bayesian optimization
- Implement Hyperband for early stopping
- Add multi-objective optimization

##  Troubleshooting

### Common Issues:

1. **Memory Error**: Reduce parameter grid size or use Random Search
2. **Long Runtime**: Decrease `n_iter` or use fewer parameter combinations
3. **Import Errors**: Install missing packages or use simple_demo.py
4. **Poor Performance**: Check data preprocessing and parameter ranges

### Performance Tips:
- Use `n_jobs=-1` for parallel processing
- Start with Random Search for exploration
- Use Grid Search for fine-tuning around good parameters
- Monitor cross-validation scores to avoid overfitting




**Happy Hyperparameter Tuning! **