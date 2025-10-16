import pandas as pd
import numpy as np
import random
import operator
import math
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from deap import base, creator, tools, algorithms
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)

# ====================== DATA PREPARATION ======================
data = """id,age,income,credit_score,loan_amount,employment_length,debt_to_income,existing_loans,education_level,marital_status,residence_type,default_history,recent_inquiries,account_age_months,transaction_frequency,avg_transaction_value,balance_amount,payment_delays_6m,customer_tenure,region,device_type,marketing_contacts,target_default,target_click,target_spend,target_conversion
CUST001,35,75000,720,25000,5.2,0.32,2,Bachelor,Married,Own,0,2,24,15,125.50,5000,1,36,Urban,Mobile,8,0,1,245.30,1
CUST002,42,68000,685,18000,3.8,0.41,1,Master,Married,Rent,1,5,18,8,85.20,3200,3,24,Urban,Desktop,12,1,0,0,0
CUST003,28,52000,655,12000,1.5,0.38,0,High School,Single,Rent,0,3,12,22,210.75,1800,0,12,Suburban,Mobile,5,0,1,189.90,1
CUST004,51,112000,745,35000,10.7,0.22,1,PhD,Married,Own,0,1,60,18,450.80,15000,0,60,Rural,Tablet,3,0,0,0,0
CUST005,33,48000,630,15000,2.3,0.47,2,Bachelor,Single,Rent,2,4,15,9,95.30,2500,2,18,Urban,Mobile,10,1,1,75.60,0
CUST006,47,82000,710,28000,7.1,0.27,1,Master,Divorced,Own,1,2,36,25,320.40,8200,1,48,Suburban,Desktop,6,0,1,412.80,1
CUST007,31,45000,590,10000,4.0,0.52,0,High School,Single,Rent,0,6,9,4,45.90,1200,0,9,Urban,Mobile,15,1,0,0,0
CUST008,39,92000,695,22000,6.5,0.29,1,Bachelor,Married,Own,0,3,30,20,280.70,6800,0,42,Rural,Desktop,4,0,0,0,0
CUST009,24,38000,610,8000,0.8,0.55,0,Associate,Single,Rent,0,7,6,7,68.40,900,3,6,Urban,Mobile,18,1,1,45.20,0
CUST010,56,105000,760,40000,12.3,0.19,2,PhD,Widowed,Own,0,0,72,30,520.10,21000,0,84,Suburban,Tablet,2,0,1,598.40,1
CUST011,29,51000,640,14000,3.2,0.36,1,Bachelor,Married,Rent,1,4,21,12,135.60,3100,1,27,Urban,Mobile,9,1,0,0,0
CUST012,44,67000,675,20000,5.9,0.31,0,Master,Married,Rent,0,3,27,16,188.90,4200,0,33,Suburban,Desktop,7,0,1,224.70,1
CUST013,37,58000,625,13000,4.7,0.42,2,Bachelor,Single,Rent,2,5,18,10,112.40,2900,2,24,Urban,Mobile,11,1,1,88.90,0
CUST014,50,95000,730,30000,8.6,0.24,1,PhD,Married,Own,0,1,48,22,380.20,12500,0,60,Rural,Desktop,3,0,0,0,0
CUST015,27,42000,605,9000,2.1,0.48,0,High School,Single,Rent,0,8,12,6,79.40,1500,1,15,Urban,Mobile,16,1,0,0,0
CUST016,40,83000,700,25000,6.8,0.26,1,Master,Married,Own,1,2,33,19,265.80,7100,1,45,Suburban,Desktop,5,0,1,335.20,1
CUST017,32,49000,615,11000,3.5,0.43,0,Bachelor,Single,Rent,0,6,15,8,98.70,2300,0,21,Urban,Mobile,13,1,1,67.80,0
CUST018,48,88000,715,32000,9.2,0.23,2,PhD,Married,Own,0,2,54,24,445.30,13800,0,72,Rural,Tablet,4,0,0,0,0
CUST019,23,36000,585,7000,1.0,0.58,0,High School,Single,Rent,0,9,8,5,62.10,800,4,9,Urban,Mobile,20,1,0,0,0
CUST020,53,98000,750,38000,11.5,0.21,1,Master,Divorced,Own,0,0,66,28,510.60,19200,0,78,Suburban,Desktop,2,0,1,612.50,1
CUST021,30,47000,620,12000,2.8,0.39,1,Bachelor,Married,Rent,1,5,24,11,128.90,3400,1,30,Urban,Mobile,8,1,0,0,0
CUST022,45,71000,690,22000,6.3,0.28,0,Associate,Married,Rent,0,3,30,17,195.40,4600,0,36,Suburban,Desktop,6,0,1,245.80,1
CUST023,38,63000,650,17000,5.0,0.35,2,Bachelor,Single,Rent,2,4,21,13,148.20,3800,2,27,Urban,Mobile,10,1,1,112.40,0
CUST024,52,102000,740,35000,10.1,0.20,1,PhD,Married,Own,0,1,57,26,425.70,16800,0,69,Rural,Desktop,3,0,0,0,0
CUST025,26,41000,600,9000,1.7,0.49,0,High School,Single,Rent,0,7,10,7,84.50,1300,1,12,Urban,Mobile,14,1,0,0,0
CUST026,41,76000,705,27000,7.4,0.25,1,Master,Married,Own,1,2,36,21,298.30,7800,1,48,Suburban,Desktop,4,0,1,378.90,1
CUST027,34,52000,635,15000,3.9,0.37,0,Bachelor,Single,Rent,0,5,18,9,105.80,2700,0,24,Urban,Mobile,11,1,1,82.10,0
CUST028,49,91000,725,33000,8.9,0.22,2,PhD,Widowed,Own,0,1,51,23,408.40,14200,0,63,Rural,Tablet,3,0,0,0,0
CUST029,25,39000,595,8000,1.3,0.50,0,Associate,Single,Rent,0,8,9,6,71.20,1100,2,10,Urban,Mobile,17,1,0,0,0
CUST030,54,110000,755,42000,12.0,0.18,1,Master,Married,Own,0,0,69,29,545.80,21500,0,81,Suburban,Desktop,1,0,1,689.30,1
CUST031,36,57000,645,16000,4.5,0.34,1,Bachelor,Married,Rent,1,4,27,14,165.70,4100,1,33,Urban,Mobile,7,1,0,0,0
CUST032,43,80000,695,29000,7.7,0.27,0,Master,Divorced,Rent,0,3,33,18,228.90,5200,0,39,Suburban,Desktop,5,0,1,289.50,1
CUST033,46,69000,680,21000,6.7,0.30,2,Bachelor,Single,Rent,2,4,24,15,178.30,4400,2,30,Urban,Mobile,9,1,1,134.20,0
CUST034,55,115000,765,45000,13.2,0.17,1,PhD,Married,Own,0,0,75,31,588.40,23800,0,87,Rural,Desktop,2,0,0,0,0
CUST035,31,50000,630,13000,2.9,0.40,0,High School,Single,Rent,0,6,12,8,92.50,1900,1,15,Urban,Mobile,12,1,0,0,0
CUST036,58,125000,775,55000,15.0,0.14,2,Master,Widowed,Own,0,0,84,35,645.20,28500,0,96,Suburban,Tablet,1,0,1,745.80,1
CUST037,27,44000,610,10000,1.9,0.46,1,Bachelor,Single,Rent,1,7,15,9,118.30,2100,2,18,Urban,Mobile,14,1,1,95.40,0
CUST038,47,85000,710,31000,8.1,0.24,0,PhD,Married,Own,0,2,45,20,325.60,8900,0,57,Rural,Desktop,4,0,0,0,0
CUST039,20,32000,560,5000,0.2,0.62,0,High School,Single,Rent,0,11,3,2,25.80,300,5,3,Urban,Mobile,22,1,0,0,0
CUST040,57,120000,770,50000,14.0,0.15,1,Master,Married,Own,0,0,78,33,598.70,25400,0,90,Suburban,Desktop,2,0,1,698.20,1
CUST041,29,46000,625,11000,2.5,0.42,1,Bachelor,Married,Rent,1,5,21,10,142.80,3200,1,27,Urban,Mobile,8,1,0,0,0
CUST042,52,99000,735,36000,10.5,0.21,0,PhD,Divorced,Own,0,1,54,25,438.90,16200,0,66,Rural,Tablet,3,0,0,0,0
CUST043,35,55000,640,18000,4.2,0.33,2,Bachelor,Single,Rent,2,4,24,12,158.40,4500,2,30,Urban,Mobile,10,1,1,125.60,0
CUST044,40,74000,700,26000,7.0,0.26,1,Master,Married,Rent,0,3,30,16,245.30,6100,0,36,Suburban,Desktop,6,0,1,312.70,1
CUST045,59,130000,780,60000,16.0,0.13,1,PhD,Married,Own,0,0,87,37,712.50,32500,0,99,Rural,Desktop,1,0,1,812.40,1
CUST046,24,37000,590,7500,1.1,0.53,0,Associate,Single,Rent,0,9,7,5,68.90,950,3,8,Urban,Mobile,19,1,1,52.30,0
CUST047,48,87000,720,34000,9.0,0.23,2,Master,Married,Own,1,2,48,22,385.40,14800,1,60,Suburban,Desktop,4,0,1,456.80,1
CUST048,33,53000,630,17000,3.7,0.38,0,Bachelor,Single,Rent,0,5,18,11,135.20,2900,0,24,Urban,Mobile,11,1,0,0,0
CUST049,60,135000,785,65000,17.0,0.12,1,PhD,Widowed,Own,0,0,90,39,765.80,35800,0,102,Suburban,Tablet,1,0,0,0,0
CUST050,36,59000,650,19000,4.8,0.32,1,Bachelor,Married,Rent,1,4,27,13,172.50,4800,1,33,Urban,Mobile,7,1,0,0,0
CUST051,44,81000,705,30000,7.9,0.25,0,Master,Divorced,Rent,0,3,33,17,265.80,6700,0,39,Suburban,Desktop,5,0,1,345.20,1
CUST052,61,140000,790,70000,18.0,0.11,2,PhD,Married,Own,0,0,93,41,812.30,38500,0,105,Rural,Desktop,0,0,1,895.60,1
CUST053,37,61000,660,20000,5.1,0.31,1,Bachelor,Single,Rent,2,4,24,14,188.90,5200,2,30,Urban,Mobile,9,1,1,148.70,0
CUST054,45,83000,710,32000,8.2,0.24,0,Master,Married,Own,0,2,39,19,312.40,7800,0,45,Suburban,Desktop,4,0,0,0,0
CUST055,62,145000,795,75000,19.0,0.10,1,PhD,Married,Own,0,0,96,43,865.70,41200,0,108,Rural,Tablet,0,0,1,945.20,1
CUST056,38,63000,665,21000,5.4,0.30,1,Bachelor,Married,Rent,1,4,27,15,205.60,5800,1,33,Urban,Mobile,6,1,0,0,0
CUST057,46,85000,715,33000,8.5,0.23,0,PhD,Divorced,Own,0,2,42,20,345.80,8200,0,48,Suburban,Desktop,3,0,1,412.50,1
CUST058,63,150000,800,80000,20.0,0.09,1,Master,Widowed,Own,0,0,99,45,912.40,43800,0,111,Rural,Desktop,0,0,0,0,0
CUST059,39,65000,670,22000,5.7,0.29,2,Bachelor,Single,Rent,2,4,30,16,225.80,6200,2,36,Urban,Mobile,8,1,1,178.90,0
CUST060,47,87000,720,34000,8.8,0.22,1,Master,Married,Own,1,2,45,21,378.90,8600,1,54,Suburban,Desktop,4,0,1,456.30,1
CUST061,64,155000,805,85000,21.0,0.08,1,PhD,Married,Own,0,0,102,47,958.70,46500,0,114,Suburban,Tablet,0,0,1,985.40,1
CUST062,40,67000,675,23000,6.0,0.28,1,Bachelor,Married,Rent,1,4,33,17,245.20,6800,1,39,Urban,Mobile,5,1,0,0,0
CUST063,48,89000,725,35000,9.1,0.21,0,PhD,Single,Own,0,2,48,22,412.30,9200,0,60,Rural,Desktop,3,0,0,0,0
CUST064,65,160000,810,90000,22.0,0.07,1,Master,Married,Own,0,0,105,49,1002.50,49200,0,117,Suburban,Desktop,0,0,1,1024.80,1
CUST065,41,69000,680,24000,6.3,0.27,2,Bachelor,Single,Rent,2,4,36,18,268.90,7200,2,42,Urban,Mobile,7,1,1,212.40,0
CUST066,49,91000,730,36000,9.4,0.20,1,Master,Married,Own,1,2,51,23,445.80,9800,1,66,Suburban,Desktop,4,0,1,512.70,1
CUST067,66,165000,815,95000,23.0,0.06,1,PhD,Widowed,Own,0,0,108,51,1048.60,51800,0,120,Rural,Tablet,0,0,0,0,0
CUST068,42,71000,685,25000,6.6,0.26,1,Bachelor,Married,Rent,1,4,39,19,295.70,7800,1,45,Urban,Mobile,6,1,0,0,0
CUST069,50,93000,735,37000,9.7,0.19,0,PhD,Divorced,Own,0,2,54,24,478.90,10400,0,72,Suburban,Desktop,3,0,1,568.40,1
CUST070,67,170000,820,100000,24.0,0.05,1,Master,Married,Own,0,0,111,53,1092.80,54500,0,123,Rural,Desktop,0,0,1,1124.50,1
CUST071,43,73000,690,26000,6.9,0.25,2,Bachelor,Single,Rent,2,4,42,20,325.60,8400,2,48,Urban,Mobile,8,1,1,258.90,0
CUST072,51,95000,740,38000,10.0,0.18,1,Master,Married,Own,1,2,57,25,512.40,11200,1,78,Suburban,Desktop,4,0,1,625.80,1
CUST073,68,175000,825,105000,25.0,0.04,1,PhD,Married,Own,0,0,114,55,1138.90,57200,0,126,Suburban,Tablet,0,0,1,1185.20,1"""

df = pd.read_csv(pd.compat.StringIO(data))

# Preprocessing
categorical_cols = ['education_level', 'marital_status', 'residence_type', 'region', 'device_type']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Define feature columns and target
feature_cols = ['age', 'income', 'credit_score', 'loan_amount', 'employment_length', 
                'debt_to_income', 'existing_loans', 'education_level', 'marital_status', 
                'residence_type', 'default_history', 'recent_inquiries', 'account_age_months',
                'transaction_frequency', 'avg_transaction_value', 'balance_amount', 
                'payment_delays_6m', 'customer_tenure', 'region', 'device_type', 'marketing_contacts']

targets = {
    'classification': ['target_default', 'target_click', 'target_conversion'],
    'regression': ['target_spend']
}

# Split data
X = df[feature_cols]
y_class = df['target_default']  # Using default prediction as example

X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42)

# ====================== GENETIC PROGRAMMING SETUP ======================
# Define primitive set for symbolic regression
pset = base.PrimitiveSet("MAIN", len(feature_cols))
pset.renameArguments(**{f"ARG{i}": feature_cols[i] for i in range(len(feature_cols))})

# Add primitives
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)
pset.addPrimitive(operator.truediv, 2)
pset.addPrimitive(operator.neg, 1)
pset.addPrimitive(math.sin, 1)
pset.addPrimitive(math.cos, 1)
pset.addPrimitive(math.tanh, 1)
pset.addPrimitive(math.log1p, 1)  # log(1+x) for safety
pset.addPrimitive(math.sqrt, 1)
pset.addPrimitive(operator.abs, 1)

# Add constants
pset.addEphemeralConstant("rand101", lambda: random.randint(-1,1))

# Define fitness and individual
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

# Initialize toolbox
toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=2, max_=5)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)

# ====================== FITNESS FUNCTION ======================
def eval_feature(individual, X_train, X_test, y_train, y_test):
    """Evaluate fitness of a generated feature"""
    try:
        # Compile the expression
        func = toolbox.compile(expr=individual)
        
        # Generate new feature
        new_feature_train = np.array([func(*row) for _, row in X_train.iterrows()])
        new_feature_test = np.array([func(*row) for _, row in X_test.iterrows()])
        
        # Handle infinite values and NaNs
        if (np.isinf(new_feature_train).any() or np.isnan(new_feature_train).any() or
            np.isinf(new_feature_test).any() or np.isnan(new_feature_test).any()):
            return -1.0,
        
        # Add new feature to dataset
        X_train_extended = X_train.copy()
        X_test_extended = X_test.copy()
        X_train_extended['engineered_feature'] = new_feature_train
        X_test_extended['engineered_feature'] = new_feature_test
        
        # Evaluate with simple model
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train_extended, y_train)
        y_pred_proba = model.predict_proba(X_test_extended)[:, 1]
        
        # Calculate AUC
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        # Penalize complex expressions
        complexity_penalty = len(individual) * 0.001
        
        return auc_score - complexity_penalty,
        
    except (FloatingPointError, ZeroDivisionError, ValueError, OverflowError):
        return -1.0,

toolbox.register("evaluate", eval_feature, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=10))
toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=10))

# ====================== GENETIC ALGORITHM ======================
def run_genetic_feature_engineering(pop_size=100, n_gen=20, cx_prob=0.5, mut_prob=0.2):
    """Run genetic programming for feature engineering"""
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(10)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)
    
    print("Starting Genetic Feature Engineering...")
    print(f"Population: {pop_size}, Generations: {n_gen}")
    
    pop, log = algorithms.eaSimple(pop, toolbox, cx_prob, mut_prob, n_gen, 
                                 stats=stats, halloffame=hof, verbose=True)
    
    return pop, log, hof

# Run the genetic algorithm
pop, log, hof = run_genetic_feature_engineering(pop_size=50, n_gen=15)

# ====================== EVALUATE BEST FEATURES ======================
print("\n" + "="*50)
print("TOP 10 ENGINEERED FEATURES")
print("="*50)

best_features = []
for i, individual in enumerate(hof):
    try:
        func = toolbox.compile(expr=individual)
        feature_name = f"engineered_feature_{i+1}"
        
        # Generate feature for full dataset
        new_feature = np.array([func(*row) for _, row in X.iterrows()])
        
        if not (np.isinf(new_feature).any() or np.isnan(new_feature).any()):
            # Evaluate feature importance
            X_extended = X.copy()
            X_extended[feature_name] = new_feature
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            cv_scores = cross_val_score(model, X_extended, y_class, cv=5, scoring='roc_auc')
            
            best_features.append({
                'feature': feature_name,
                'expression': str(individual),
                'mean_auc': cv_scores.mean(),
                'std_auc': cv_scores.std(),
                'complexity': len(individual)
            })
            
            print(f"\nFeature {i+1}:")
            print(f"Expression: {individual}")
            print(f"Mean AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
            print(f"Complexity: {len(individual)} nodes")
            
    except Exception as e:
        continue

# Sort by performance
best_features.sort(key=lambda x: x['mean_auc'], reverse=True)

# ====================== VISUALIZATION ======================
# Plot evolution
gen = log.select("gen")
avg_fitness = log.select("avg")
max_fitness = log.select("max")

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(gen, avg_fitness, 'b-', label="Average Fitness")
plt.plot(gen, max_fitness, 'r-', label="Max Fitness")
plt.xlabel("Generation")
plt.ylabel("Fitness (AUC)")
plt.title("Genetic Algorithm Evolution")
plt.legend()
plt.grid(True, alpha=0.3)

# Plot feature performance
plt.subplot(2, 2, 2)
top_features = best_features[:8]
feature_names = [f['feature'] for f in top_features]
auc_scores = [f['mean_auc'] for f in top_features]
complexities = [f['complexity'] for f in top_features]

x_pos = np.arange(len(feature_names))
plt.bar(x_pos, auc_scores, alpha=0.7)
plt.xticks(x_pos, [f'F{i+1}' for i in range(len(feature_names))])
plt.ylabel('AUC Score')
plt.title('Top Engineered Features Performance')
plt.grid(True, alpha=0.3)

# Plot complexity vs performance
plt.subplot(2, 2, 3)
plt.scatter([f['complexity'] for f in best_features], 
           [f['mean_auc'] for f in best_features], alpha=0.6)
plt.xlabel('Expression Complexity (nodes)')
plt.ylabel('AUC Score')
plt.title('Complexity vs Performance')
plt.grid(True, alpha=0.3)

# Compare with original features
plt.subplot(2, 2, 4)
original_model = RandomForestClassifier(n_estimators=100, random_state=42)
original_cv = cross_val_score(original_model, X, y_class, cv=5, scoring='roc_auc')

best_engineered_auc = best_features[0]['mean_auc'] if best_features else 0

plt.bar(['Original', 'Best Engineered'], 
        [original_cv.mean(), best_engineered_auc],
        yerr=[original_cv.std()*2, best_features[0]['std_auc']*2 if best_features else 0],
        alpha=0.7, capsize=5)
plt.ylabel('AUC Score')
plt.title('Original vs Engineered Features')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================== FEATURE ANALYSIS ======================
print("\n" + "="*50)
print("FEATURE ANALYSIS")
print("="*50)

# Add best engineered feature to dataset
if best_features:
    best_individual = hof[0]
    best_func = toolbox.compile(expr=best_individual)
    df['best_engineered_feature'] = [best_func(*row) for _, row in X.iterrows()]
    
    # Feature importance analysis
    X_with_engineered = X.copy()
    X_with_engineered['best_engineered'] = df['best_engineered_feature']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_with_engineered, y_class)
    
    # Get feature importances
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': X_with_engineered.columns,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features (including engineered):")
    print(feature_importance_df.head(10))
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    top_10_features = feature_importance_df.head(10)
    plt.barh(range(len(top_10_features)), top_10_features['importance'])
    plt.yticks(range(len(top_10_features)), top_10_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 10 Feature Importances (with Engineered Features)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

# ====================== MODEL PERFORMANCE COMPARISON ======================
print("\n" + "="*50)
print("MODEL PERFORMANCE COMPARISON")
print("="*50)

# Compare different feature sets
feature_sets = {
    'Original Features': X,
    'Top 3 Engineered': None,
    'All Engineered': None
}

# Create feature sets
if len(best_features) >= 3:
    # Top 3 engineered features
    X_top3 = X.copy()
    for i in range(3):
        individual = hof[i]
        func = toolbox.compile(expr=individual)
        feature_name = f"engineered_feature_{i+1}"
        X_top3[feature_name] = [func(*row) for _, row in X.iterrows()]
    feature_sets['Top 3 Engineered'] = X_top3
    
    # All engineered features
    X_all_engineered = X.copy()
    for i, individual in enumerate(hof[:10]):  # Top 10 engineered features
        try:
            func = toolbox.compile(expr=individual)
            feature_name = f"engineered_feature_{i+1}"
            X_all_engineered[feature_name] = [func(*row) for _, row in X.iterrows()]
        except:
            continue
    feature_sets['All Engineered'] = X_all_engineered

# Evaluate each feature set
results = []
for feature_set_name, feature_data in feature_sets.items():
    if feature_data is not None:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        cv_scores = cross_val_score(model, feature_data, y_class, cv=5, scoring='roc_auc')
        
        results.append({
            'Feature Set': feature_set_name,
            'Mean AUC': cv_scores.mean(),
            'Std AUC': cv_scores.std(),
            'Number of Features': feature_data.shape[1]
        })

results_df = pd.DataFrame(results)
print("\nPerformance Comparison:")
print(results_df.to_string(index=False))

# ====================== BUSINESS INSIGHTS ======================
print("\n" + "="*50)
print("BUSINESS INSIGHTS")
print("="*50)

if best_features:
    best_feature = best_features[0]
    print(f"Best engineered feature improved AUC by {best_feature['mean_auc'] - original_cv.mean():.4f}")
    print(f"Relative improvement: {(best_feature['mean_auc'] - original_cv.mean()) / original_cv.mean() * 100:.2f}%")
    print(f"\nBest feature expression: {best_feature['expression']}")
    
    # Interpret the best feature
    print("\nFeature Interpretation:")
    print("This engineered feature combines multiple customer attributes to create")
    print("a powerful predictor of default risk using mathematical transformations.")

print("\nGenetic Feature Engineering completed successfully!")
