import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

class FitnessEvaluator:
    def __init__(self, config, X_train, X_test, y_train, y_test, problem_type='classification'):
        self.config = config
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.problem_type = problem_type
        self.model = self._initialize_model()
        
    def _initialize_model(self):
        """Initialize the evaluation model based on problem type"""
        model_config = self.config['model']['params']
        
        if self.problem_type == 'classification':
            return RandomForestClassifier(**model_config)
        else:  # regression
            return RandomForestRegressor(**model_config)
    
    def evaluate_individual(self, individual, toolbox):
        """Evaluate fitness of a genetic programming individual"""
        try:
            # Compile the expression
            func = toolbox.compile(expr=individual)
            
            # Generate new feature
            new_feature_train = self._generate_feature(func, self.X_train)
            new_feature_test = self._generate_feature(func, self.X_test)
            
            # Check for invalid values
            if self._has_invalid_values(new_feature_train, new_feature_test):
                return -1.0,
            
            # Create extended dataset
            X_train_extended, X_test_extended = self._create_extended_dataset(
                new_feature_train, new_feature_test)
            
            # Evaluate performance
            performance = self._evaluate_performance(X_train_extended, X_test_extended)
            
            # Apply complexity penalty
            complexity_penalty = len(individual) * self.config['features']['complexity_penalty']
            fitness = performance - complexity_penalty
            
            return fitness,
            
        except (FloatingPointError, ZeroDivisionError, ValueError, OverflowError):
            return -1.0,
    
    def _generate_feature(self, func, X):
        """Generate feature values using the compiled function"""
        return np.array([func(*row) for _, row in X.iterrows()])
    
    def _has_invalid_values(self, feature_train, feature_test):
        """Check for invalid values in generated features"""
        return (np.isinf(feature_train).any() or np.isnan(feature_train).any() or
                np.isinf(feature_test).any() or np.isnan(feature_test).any())
    
    def _create_extended_dataset(self, feature_train, feature_test):
        """Create datasets with engineered feature"""
        X_train_extended = self.X_train.copy()
        X_test_extended = self.X_test.copy()
        
        X_train_extended['engineered_feature'] = feature_train
        X_test_extended['engineered_feature'] = feature_test
        
        return X_train_extended, X_test_extended
    
    def _evaluate_performance(self, X_train, X_test):
        """Evaluate model performance with the engineered feature"""
        if self.problem_type == 'classification':
            return self._evaluate_classification(X_train, X_test)
        else:
            return self._evaluate_regression(X_train, X_test)
    
    def _evaluate_classification(self, X_train, X_test):
        """Evaluate classification performance"""
        self.model.fit(X_train, self.y_train)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        return roc_auc_score(self.y_test, y_pred_proba)
    
    def _evaluate_regression(self, X_train, X_test):
        """Evaluate regression performance"""
        self.model.fit(X_train, self.y_train)
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(self.y_test, y_pred)
        return 1.0 / (1.0 + mse)  # Convert MSE to fitness (higher is better)
