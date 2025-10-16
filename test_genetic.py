import pytest
import pandas as pd
import numpy as np
from src.genetic.primitives import PrimitiveSet
from src.genetic.fitness import FitnessEvaluator
from src.features.generator import GeneticFeatureGenerator

class TestGeneticFeatureEngineering:
    def test_primitive_set_creation(self):
        """Test that primitive set can be created with features"""
        config = {
            'primitives': {
                'arithmetic': ['add', 'sub', 'mul', 'div'],
                'trigonometric': ['sin', 'cos'],
                'logarithmic': ['log1p', 'sqrt'],
                'other': ['abs', 'neg']
            }
        }
        
        primitive_set = PrimitiveSet(config)
        feature_names = ['age', 'income', 'credit_score']
        pset = primitive_set.create_primitive_set(feature_names)
        
        assert pset is not None
        assert len(pset.terminals[object]) == len(feature_names) + 2  # +2 for constants
    
    def test_fitness_evaluation(self, sample_data):
        """Test fitness evaluation with sample data"""
        X_train, X_test, y_train, y_test = sample_data
        config = {
            'model': {
                'params': {
                    'n_estimators': 10,
                    'random_state': 42
                }
            },
            'features': {
                'complexity_penalty': 0.001
            }
        }
        
        evaluator = FitnessEvaluator(config, X_train, X_test, y_train, y_test)
        
        # Test with a simple expression (mock individual)
        class MockIndividual:
            def __init__(self):
                self.height = 3
        
        individual = MockIndividual()
        
        # This is a simplified test - in practice, you'd use actual DEAP individuals
        assert evaluator is not None
    
    def test_feature_generator_initialization(self):
        """Test feature generator initialization"""
        config = {
            'genetic': {
                'population_size': 10,
                'generations': 5,
                'crossover_prob': 0.7,
                'mutation_prob': 0.1,
                'tournament_size': 3,
                'hall_of_fame_size': 5
            },
            'features': {
                'max_depth': 5,
                'complexity_penalty': 0.001
            },
            'primitives': {
                'arithmetic': ['add', 'sub'],
                'trigonometric': [],
                'logarithmic': [],
                'other': []
            }
        }
        
        generator = GeneticFeatureGenerator(config)
        assert generator.config == config

@pytest.fixture
def sample_data():
    """Create sample data for testing"""
    n_samples = 100
    np.random.seed(42)
    
    X_train = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(0, 1, n_samples),
        'feature3': np.random.normal(0, 1, n_samples)
    })
    
    X_test = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(0, 1, n_samples),
        'feature3': np.random.normal(0, 1, n_samples)
    })
    
    # Create target with some relationship to features
    y_train = (X_train['feature1'] + X_train['feature2'] > 0).astype(int)
    y_test = (X_test['feature1'] + X_test['feature2'] > 0).astype(int)
    
    return X_train, X_test, y_train, y_test
