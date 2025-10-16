import pandas as pd
import numpy as np
from deap import base, creator, tools, algorithms
from .evaluator import FeatureEvaluator
import logging

class GeneticFeatureGenerator:
    def __init__(self, config):
        self.config = config
        self.toolbox = None
        self.pset = None
        self.hof = None
        self.log = None
        
    def setup_genetic_algorithm(self, feature_names, problem_type='classification'):
        """Setup the genetic programming environment"""
        # Create primitive set
        from ..genetic.primitives import PrimitiveSet
        primitive_set = PrimitiveSet(self.config)
        self.pset = primitive_set.create_primitive_set(feature_names)
        
        # Create fitness and individual classes
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)
        
        # Initialize toolbox
        self.toolbox = base.Toolbox()
        self.toolbox.register("expr", gp.genHalfAndHalf, pset=self.pset, 
                           min_=2, max_=self.config['features']['max_depth'])
        self.toolbox.register("individual", tools.initIterate, creator.Individual, self.toolbox.expr)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("compile", gp.compile, pset=self.pset)
        
        return self.toolbox
    
    def run_feature_generation(self, X_train, X_test, y_train, y_test, problem_type='classification'):
        """Run the genetic feature engineering process"""
        logging.info("Starting genetic feature engineering...")
        
        # Setup genetic algorithm
        feature_names = X_train.columns.tolist()
        self.setup_genetic_algorithm(feature_names, problem_type)
        
        # Setup fitness evaluation
        fitness_evaluator = FitnessEvaluator(
            self.config, X_train, X_test, y_train, y_test, problem_type)
        
        self.toolbox.register("evaluate", fitness_evaluator.evaluate_individual, toolbox=self.toolbox)
        self.toolbox.register("select", tools.selTournament, 
                           tournsize=self.config['genetic']['tournament_size'])
        self.toolbox.register("mate", gp.cxOnePoint)
        self.toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
        self.toolbox.register("mutate", gp.mutUniform, expr=self.toolbox.expr_mut, pset=self.pset)
        
        # Add complexity limits
        self.toolbox.decorate("mate", gp.staticLimit(
            key=operator.attrgetter("height"), 
            max_value=self.config['features']['max_depth']))
        self.toolbox.decorate("mutate", gp.staticLimit(
            key=operator.attrgetter("height"), 
            max_value=self.config['features']['max_depth']))
        
        # Initialize population and hall of fame
        pop = self.toolbox.population(n=self.config['genetic']['population_size'])
        self.hof = tools.HallOfFame(self.config['genetic']['hall_of_fame_size'])
        
        # Setup statistics
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        # Run evolution
        pop, self.log = algorithms.eaSimple(
            pop, self.toolbox,
            cxpb=self.config['genetic']['crossover_prob'],
            mutpb=self.config['genetic']['mutation_prob'],
            ngen=self.config['genetic']['generations'],
            stats=stats,
            halloffame=self.hof,
            verbose=True
        )
        
        logging.info("Genetic feature engineering completed")
        return pop, self.log, self.hof
    
    def get_best_features(self, X, y, problem_type='classification'):
        """Get the best engineered features with performance metrics"""
        if self.hof is None:
            raise ValueError("Must run feature generation first")
        
        best_features = []
        for i, individual in enumerate(self.hof):
            try:
                func = self.toolbox.compile(expr=individual)
                feature_name = f"engineered_feature_{i+1}"
                
                # Generate feature
                new_feature = self._generate_feature(func, X)
                
                if not self._has_invalid_values(new_feature):
                    # Evaluate feature
                    evaluator = FeatureEvaluator(self.config, problem_type)
                    performance = evaluator.evaluate_feature(X, new_feature, y)
                    
                    best_features.append({
                        'name': feature_name,
                        'expression': str(individual),
                        'function': func,
                        'performance': performance,
                        'complexity': len(individual)
                    })
                    
            except Exception as e:
                logging.warning(f"Failed to evaluate feature {i+1}: {e}")
                continue
        
        # Sort by performance
        best_features.sort(key=lambda x: x['performance']['mean'], reverse=True)
        return best_features
    
    def _generate_feature(self, func, X):
        """Generate feature values"""
        return np.array([func(*row) for _, row in X.iterrows()])
    
    def _has_invalid_values(self, feature):
        """Check for invalid values"""
        return np.isinf(feature).any() or np.isnan(feature).any()
