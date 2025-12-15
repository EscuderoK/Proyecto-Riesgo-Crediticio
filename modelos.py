import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Modelos
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from imblearn.ensemble import BalancedBaggingClassifier # Especial para desbalance

# Métricas y Preprocesamiento
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score


#Balanceo
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

# Funció N°1

def modelo_sin_balanceo(df, features,target):
    # 1. Preparación de Datos
    X = df[features].replace([np.inf, -np.inf], np.nan) # Limpieza de infinitos
    y = df[target]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Calcular ratio para XGBoost (Negativos / Positivos)
    scale_pos_weight = float(np.sum(y == 0)) / np.sum(y == 1)

    # 2. Definición del Pipeline de Comparación

    models_to_evaluate = [
        ('Decision Tree', DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)),
        ('Random Forest', RandomForestClassifier(n_estimators=100, max_depth=7, class_weight='balanced', random_state=42, n_jobs=-1)),
        ('Balanced Bagging', BalancedBaggingClassifier(sampling_strategy='auto', random_state=42, n_jobs=-1)), 
        ('XGBoost', XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric='logloss', use_label_encoder=False, random_state=42, n_jobs=-1)),
        ('K-NN', KNeighborsClassifier(n_neighbors=30, n_jobs=-1)), # n_neighbors alto para reducir ruido
        ('Naive Bayes', GaussianNB())
    ]

    results_list = []

    print("--- Iniciando Pipeline de Evaluación ---")

    for name, model in models_to_evaluate:
        # Construimos un pipeline individual para cada modelo
        # Paso 1: Imputar nulos (mediana) -> Paso 2: Escalar (Z-score) -> Paso 3: Modelo
        # Escalar es CRÍTICO para K-NN y ayuda a la convergencia de otros
        pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')), 
            ('scaler', StandardScaler()), 
            ('classifier', model)
        ])
        
        # Entrenar
        pipe.fit(X_train, y_train)
        
        # Predecir (Clase y Probabilidad)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        
        # Calcular Métricas
        auc = roc_auc_score(y_test, y_proba)
        recall = recall_score(y_test, y_pred)       # Capacidad de encontrar "Malos"
        precision = precision_score(y_test, y_pred) # De los que dije "Malos", cuántos lo eran
        f1 = f1_score(y_test, y_pred)
        
        # Guardar resultados
        results_list.append({
            'Modelo': name,
            'AUC': auc,
            'Recall (Sensibilidad)': recall,
            'Precision': precision,
            'F1-Score': f1
        })
        
        print(f"modelo evaluado: {name} -> AUC: {auc:.4f}")

    # 3. Visualización de Resultados
    results_df = pd.DataFrame(results_list).sort_values(by='AUC', ascending=False)

    print("\n--- TABLA COMPARATIVA DE RENDIMIENTO ---")
    print(results_df)

    # Gráfico
    #plt.figure(figsize=(12, 6))
    #sns.barplot(x='AUC', y='Modelo', data=results_df, palette='viridis')
    #plt.title('Comparación de Modelos por AUC (Poder de Discriminación)')
    #plt.axvline(x=0.5, color='r', linestyle='--', label='Azar (0.5)')
    #plt.xlim(0.4, 0.8)
    #plt.show()

    # Gráfico secundario: Trade-off Precision vs Recall
    #plt.figure(figsize=(10, 6))
    #sns.scatterplot(data=results_df, x='Recall (Sensibilidad)', y='Precision', hue='Modelo', s=200, style='Modelo')
    #plt.title('Trade-off: Precision vs Recall')
    #plt.grid(True)
    #plt.show()


def modelo_con_balanceo(df, features,target, balanceo, random_state=42):
    # 1. Preparación de Datos
    X = df[features].replace([np.inf, -np.inf], np.nan) # Limpieza de infinitos
    y = df[target]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    if balanceo == 'SMOTE':
        sampler = SMOTE(random_state=random_state)

    elif balanceo == 'UnderSampling':
        sampler = RandomUnderSampler(random_state=random_state)

    elif balanceo == 'SMOTETomek':
        sampler = SMOTETomek(random_state=random_state)

    else:
        raise ValueError("La técnica debe ser: 'SMOTE', 'UnderSampling' o 'SMOTETomek'")
    
    # Aplicar el balanceo solo al conjunto de entrenamiento 
    X_train_bal, y_train_bal = sampler.fit_resample(X_train, y_train)

    # Calcular ratio para XGBoost (Negativos / Positivos)
    scale_pos_weight = float(np.sum(y == 0)) / np.sum(y == 1)

    # 2. Definición del Pipeline de Comparación

    models_to_evaluate = [
        ('Decision Tree', DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)),
        ('Random Forest', RandomForestClassifier(n_estimators=100, max_depth=7, class_weight='balanced', random_state=42, n_jobs=-1)),
        ('Balanced Bagging', BalancedBaggingClassifier(sampling_strategy='auto', random_state=42, n_jobs=-1)), 
        ('XGBoost', XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric='logloss', use_label_encoder=False, random_state=42, n_jobs=-1)),
        ('K-NN', KNeighborsClassifier(n_neighbors=30, n_jobs=-1)), # n_neighbors alto para reducir ruido
        ('Naive Bayes', GaussianNB())
    ]

    results_list = []

    print("--- Iniciando Pipeline de Evaluación ---")

    for name, model in models_to_evaluate:
        # Construimos un pipeline individual para cada modelo
        # Paso 1: Imputar nulos (mediana) -> Paso 2: Escalar (Z-score) -> Paso 3: Modelo
        # Escalar es CRÍTICO para K-NN y ayuda a la convergencia de otros
        pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')), 
            ('scaler', StandardScaler()), 
            ('classifier', model)
        ])
        
        # Entrenar
        pipe.fit(X_train_bal, y_train_bal)
        
        # Predecir (Clase y Probabilidad)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        
        # Calcular Métricas
        auc = roc_auc_score(y_test, y_proba)
        recall = recall_score(y_test, y_pred)       # Capacidad de encontrar "Malos"
        precision = precision_score(y_test, y_pred) # De los que dije "Malos", cuántos lo eran
        f1 = f1_score(y_test, y_pred)
        
        # Guardar resultados
        results_list.append({
            'Modelo': name,
            'AUC': auc,
            'Recall (Sensibilidad)': recall,
            'Precision': precision,
            'F1-Score': f1
        })
        
        print(f"modelo evaluado: {name} -> AUC: {auc:.4f}")

    # 3. Visualización de Resultados
    results_df = pd.DataFrame(results_list).sort_values(by='AUC', ascending=False)

    print("\n--- TABLA COMPARATIVA DE RENDIMIENTO ---")
    print(results_df)

    # Gráfico
    plt.figure(figsize=(12, 6))
    sns.barplot(x='AUC', y='Modelo', data=results_df, palette='viridis')
    plt.title('Comparación de Modelos por AUC (Poder de Discriminación)')
    plt.axvline(x=0.5, color='r', linestyle='--', label='Azar (0.5)')
    plt.xlim(0.4, 0.8)
    plt.show()

    # Gráfico secundario: Trade-off Precision vs Recall
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=results_df, x='Recall (Sensibilidad)', y='Precision', hue='Modelo', s=200, style='Modelo')
    plt.title('Trade-off: Precision vs Recall')
    plt.grid(True)
    plt.show()