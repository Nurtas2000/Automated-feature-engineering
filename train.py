#!/usr/bin/env python3
import argparse
import yaml
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from src.features.generator import GeneticFeatureGenerator
from src.utils.visualization import ResultVisualizer
from src.analysis.insights import FeatureAnalyzer
import warnings
warnings.filterwarnings('ignore')

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('genetic_feature_engineering.log'),
            logging.StreamHandler()
        ]
    )

def main(config_path):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    setup_logging()
    
    # Load data
    logging.info("Loading data...")
    df = pd.read_csv(config['data']['file_path'])
    
    # Preprocess data
    from src.utils.helpers import DataPreprocessor
    preprocessor = DataPreprocessor(config)
    df_processed = preprocessor.preprocess_data(df)
    
    # Select target and features
    target_col = config['data']['target_columns']['classification'][0]  # Use first classification target
    feature_cols = (config['data']['feature_columns']['numerical'] + 
                   config['data']['feature_columns']['categorical'])
    
    X = df_processed[feature_cols]
    y = df_processed[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['data']['preprocessing']['test_size'],
        random_state=42,
        stratify=y
    )
    
    # Run genetic feature engineering
    logging.info("Starting genetic feature engineering...")
    generator = GeneticFeatureGenerator(config)
    pop, log, hof = generator.run_feature_generation(
        X_train, X_test, y_train, y_test, problem_type='classification')
    
    # Get best features
    logging.info("Evaluating best features...")
    best_features = generator.get_best_features(X, y, problem_type='classification')
    
    # Save results
    import joblib
    joblib.dump(best_features, 'models/features/best_features.pkl')
    logging.info("Saved best features to models/features/best_features.pkl")
    
    # Create visualizations
    logging.info("Creating visualizations...")
    visualizer = ResultVisualizer()
    visualizer.create_evolution_plot(log, 'results/evolution.png')
    visualizer.create_feature_performance_plot(best_features, 'results/feature_performance.png')
    
    # Generate insights
    logging.info("Generating insights...")
    analyzer = FeatureAnalyzer(config)
    insights = analyzer.analyze_features(best_features, X, y)
    
    # Save insights
    with open('results/insights.txt', 'w') as f:
        for insight in insights:
            f.write(f"{insight}\n")
    
    logging.info("Genetic feature engineering completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True,
                      help='Path to configuration file')
    args = parser.parse_args()
    main(args.config)
