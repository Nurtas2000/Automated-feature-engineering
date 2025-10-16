import operator
import math
import random
from deap import gp
import numpy as np

class PrimitiveSet:
    def __init__(self, config):
        self.config = config
        self.pset = gp.PrimitiveSet("MAIN", 1)  # Will be updated with actual number of features
        
    def create_primitive_set(self, feature_names):
        """Create primitive set with feature arguments"""
        self.pset = gp.PrimitiveSet("MAIN", len(feature_names))
        
        # Rename arguments to feature names
        for i, name in enumerate(feature_names):
            self.pset.renameArguments(**{f"ARG{i}": name})
        
        # Add arithmetic primitives
        if "add" in self.config['primitives']['arithmetic']:
            self.pset.addPrimitive(operator.add, 2)
        if "sub" in self.config['primitives']['arithmetic']:
            self.pset.addPrimitive(operator.sub, 2)
        if "mul" in self.config['primitives']['arithmetic']:
            self.pset.addPrimitive(operator.mul, 2)
        if "div" in self.config['primitives']['arithmetic']:
            self.pset.addPrimitive(self.protected_division, 2)
            
        # Add trigonometric primitives
        if "sin" in self.config['primitives']['trigonometric']:
            self.pset.addPrimitive(math.sin, 1)
        if "cos" in self.config['primitives']['trigonometric']:
            self.pset.addPrimitive(math.cos, 1)
        if "tanh" in self.config['primitives']['trigonometric']:
            self.pset.addPrimitive(math.tanh, 1)
            
        # Add logarithmic primitives
        if "log1p" in self.config['primitives']['logarithmic']:
            self.pset.addPrimitive(math.log1p, 1)
        if "sqrt" in self.config['primitives']['logarithmic']:
            self.pset.addPrimitive(self.protected_sqrt, 1)
            
        # Add other primitives
        if "abs" in self.config['primitives']['other']:
            self.pset.addPrimitive(operator.abs, 1)
        if "neg" in self.config['primitives']['other']:
            self.pset.addPrimitive(operator.neg, 1)
            
        # Add constants
        self.pset.addEphemeralConstant("rand101", lambda: random.randint(-1, 1))
        self.pset.addEphemeralConstant("randFloat", lambda: random.uniform(-1, 1))
        
        return self.pset
    
    @staticmethod
    def protected_division(left, right):
        """Protected division to handle division by zero"""
        if abs(right) < 1e-10:
            return 1.0
        return left / right
    
    @staticmethod
    def protected_sqrt(x):
        """Protected square root to handle negative values"""
        return math.sqrt(abs(x))
    
    @staticmethod
    def protected_log(x):
        """Protected logarithm"""
        return math.log(abs(x) + 1e-10)
