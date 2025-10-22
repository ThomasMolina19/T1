"""
Problema 1: Efecto de la Regularización sobre el Sesgo y la Varianza
Aprendizaje Automático - Universidad Nacional de Colombia
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import seaborn as sns
from tqdm import tqdm

# Configuración para reproducibilidad y visualización
np.random.seed(42)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# =============================================
# 1. GENERACIÓN DE DATOS SINTÉTICOS
# =============================================

def generate_synthetic_data(n_samples=100, n_features=20, noise_level=0.5, true_coefficients=None):
    """
    Genera datos sintéticos con relación lineal conocida y ruido controlado.
    
    Parámetros:
    - n_samples: número de muestras
    - n_features: número de características
    - noise_level: desviación estándar del ruido
    - true_coefficients: coeficientes verdaderos (si None, se generan aleatoriamente)
    """
    # Generar matriz de características con correlación moderada
    X = np.random.randn(n_samples, n_features)
    
    # Añadir correlación entre algunas características
    for i in range(0, n_features-1, 2):
        X[:, i+1] = 0.8 * X[:, i] + 0.2 * np.random.randn(n_samples)
    
    # Definir coeficientes verdaderos (solo algunos no-cero para simular esparcidad)
    if true_coefficients is None:
        true_coefficients = np.zeros(n_features)
        # Solo 30% de las características tienen coeficientes significativos
        n_active = int(0.3 * n_features)
        active_indices = np.random.choice(n_features, n_active, replace=False)
        true_coefficients[active_indices] = np.random.randn(n_active) * 3
    
    # Generar variable objetivo con ruido
    y = X @ true_coefficients + np.random.randn(n_samples) * noise_level
    
    return X, y, true_coefficients

# =============================================
# 2. ESTIMACIÓN DE SESGO Y VARIANZA
# =============================================

def estimate_bias_variance(X, y, true_coefficients, alpha_values, n_iterations=100, test_size=0.3):
    """
    Estima el sesgo y la varianza para diferentes valores de regularización.
    
    El sesgo mide qué tan lejos está la predicción promedio del valor verdadero.
    La varianza mide cuánto varían las predicciones entre diferentes muestras de entrenamiento.
    """
    n_samples = X.shape[0]
    
    # Almacenar resultados
    results = {
        'alpha': [],
        'bias_ridge': [], 'variance_ridge': [], 'mse_ridge': [],
        'bias_lasso': [], 'variance_lasso': [], 'mse_lasso': [],
        'bias_ols': [], 'variance_ols': [], 'mse_ols': []
    }
    
    # Para cada valor de alpha
    for alpha in tqdm(alpha_values, desc="Evaluando alphas"):
        # Almacenar predicciones para calcular sesgo y varianza
        predictions_ridge = []
        predictions_lasso = []
        predictions_ols = []
        
        # Múltiples iteraciones con diferentes splits
        for iteration in range(n_iterations):
            # Split aleatorio
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=iteration
            )
            
            # Estandarizar datos
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Entrenar modelos
            # Ridge
            ridge = Ridge(alpha=alpha, random_state=42)
            ridge.fit(X_train_scaled, y_train)
            pred_ridge = ridge.predict(X_test_scaled)
            predictions_ridge.append(pred_ridge)
            
            # Lasso
            lasso = Lasso(alpha=alpha, max_iter=2000, random_state=42)
            lasso.fit(X_train_scaled, y_train)
            pred_lasso = lasso.predict(X_test_scaled)
            predictions_lasso.append(pred_lasso)
            
            # OLS (sin regularización)
            ols = LinearRegression()
            ols.fit(X_train_scaled, y_train)
            pred_ols = ols.predict(X_test_scaled)
            predictions_ols.append(pred_ols)
        
        # Convertir a arrays
        predictions_ridge = np.array(predictions_ridge)
        predictions_lasso = np.array(predictions_lasso)
        predictions_ols = np.array(predictions_ols)
        
        # Calcular sesgo y varianza
        # Sesgo^2 = E[(E[predicción] - valor_real)^2]
        # Varianza = E[Var(predicción)]
        
        # Para Ridge
        mean_pred_ridge = np.mean(predictions_ridge, axis=0)
        bias_ridge = np.mean((mean_pred_ridge - y_test)**2)
        variance_ridge = np.mean(np.var(predictions_ridge, axis=0))
        mse_ridge = bias_ridge + variance_ridge
        
        # Para Lasso
        mean_pred_lasso = np.mean(predictions_lasso, axis=0)
        bias_lasso = np.mean((mean_pred_lasso - y_test)**2)
        variance_lasso = np.mean(np.var(predictions_lasso, axis=0))
        mse_lasso = bias_lasso + variance_lasso
        
        # Para OLS
        mean_pred_ols = np.mean(predictions_ols, axis=0)
        bias_ols = np.mean((mean_pred_ols - y_test)**2)
        variance_ols = np.mean(np.var(predictions_ols, axis=0))
        mse_ols = bias_ols + variance_ols
        
        # Guardar resultados
        results['alpha'].append(alpha)
        results['bias_ridge'].append(bias_ridge)
        results['variance_ridge'].append(variance_ridge)
        results['mse_ridge'].append(mse_ridge)
        results['bias_lasso'].append(bias_lasso)
        results['variance_lasso'].append(variance_lasso)
        results['mse_lasso'].append(mse_lasso)
        results['bias_ols'].append(bias_ols)
        results['variance_ols'].append(variance_ols)
        results['mse_ols'].append(mse_ols)
    
    return pd.DataFrame(results)

# =============================================
# 3. ANÁLISIS DE COEFICIENTES
# =============================================

def analyze_coefficients(X, y, true_coefficients, alpha_values):
    """
    Analiza cómo cambian las magnitudes de los coeficientes con la regularización.
    """
    # Estandarizar datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Almacenar coeficientes
    coef_ridge = []
    coef_lasso = []
    
    for alpha in alpha_values:
        # Ridge
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_scaled, y)
        coef_ridge.append(ridge.coef_)
        
        # Lasso
        lasso = Lasso(alpha=alpha, max_iter=2000)
        lasso.fit(X_scaled, y)
        coef_lasso.append(lasso.coef_)
    
    # OLS (sin regularización)
    ols = LinearRegression()
    ols.fit(X_scaled, y)
    coef_ols = ols.coef_
    
    return np.array(coef_ridge), np.array(coef_lasso), coef_ols, true_coefficients

# =============================================
# 4. VISUALIZACIÓN
# =============================================

def plot_bias_variance_tradeoff(results_df):
    """
    Visualiza el trade-off entre sesgo y varianza para diferentes valores de alpha.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Ridge - Sesgo y Varianza
    ax = axes[0, 0]
    ax.semilogx(results_df['alpha'], results_df['bias_ridge'], label='Sesgo²', marker='o', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['variance_ridge'], label='Varianza', marker='s', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['mse_ridge'], label='MSE Total', marker='^', linewidth=2, linestyle='--')
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Error', fontsize=11)
    ax.set_title('Ridge: Descomposición Sesgo-Varianza', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Lasso - Sesgo y Varianza
    ax = axes[0, 1]
    ax.semilogx(results_df['alpha'], results_df['bias_lasso'], label='Sesgo²', marker='o', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['variance_lasso'], label='Varianza', marker='s', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['mse_lasso'], label='MSE Total', marker='^', linewidth=2, linestyle='--')
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Error', fontsize=11)
    ax.set_title('Lasso: Descomposición Sesgo-Varianza', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Comparación de MSE
    ax = axes[0, 2]
    ax.semilogx(results_df['alpha'], results_df['mse_ridge'], label='Ridge', marker='o', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['mse_lasso'], label='Lasso', marker='s', linewidth=2)
    ax.axhline(y=results_df['mse_ols'].iloc[0], color='red', linestyle='--', label='OLS', linewidth=2)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('MSE Total', fontsize=11)
    ax.set_title('Comparación de MSE Total', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Comparación de Sesgo
    ax = axes[1, 0]
    ax.semilogx(results_df['alpha'], results_df['bias_ridge'], label='Ridge', marker='o', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['bias_lasso'], label='Lasso', marker='s', linewidth=2)
    ax.axhline(y=results_df['bias_ols'].iloc[0], color='red', linestyle='--', label='OLS', linewidth=2)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Sesgo²', fontsize=11)
    ax.set_title('Comparación de Sesgo²', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Comparación de Varianza
    ax = axes[1, 1]
    ax.semilogx(results_df['alpha'], results_df['variance_ridge'], label='Ridge', marker='o', linewidth=2)
    ax.semilogx(results_df['alpha'], results_df['variance_lasso'], label='Lasso', marker='s', linewidth=2)
    ax.axhline(y=results_df['variance_ols'].iloc[0], color='red', linestyle='--', label='OLS', linewidth=2)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Varianza', fontsize=11)
    ax.set_title('Comparación de Varianza', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Ratio Sesgo/Varianza
    ax = axes[1, 2]
    ratio_ridge = results_df['bias_ridge'] / (results_df['variance_ridge'] + 1e-10)
    ratio_lasso = results_df['bias_lasso'] / (results_df['variance_lasso'] + 1e-10)
    ax.semilogx(results_df['alpha'], ratio_ridge, label='Ridge', marker='o', linewidth=2)
    ax.semilogx(results_df['alpha'], ratio_lasso, label='Lasso', marker='s', linewidth=2)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Ratio Sesgo²/Varianza', fontsize=11)
    ax.set_title('Ratio Sesgo²/Varianza', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_coefficient_paths(coef_ridge, coef_lasso, coef_ols, true_coef, alpha_values):
    """
    Visualiza cómo cambian los coeficientes con diferentes valores de regularización.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Ridge coefficient paths
    ax = axes[0]
    for i in range(coef_ridge.shape[1]):
        ax.semilogx(alpha_values, coef_ridge[:, i], alpha=0.7, linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Valor del Coeficiente', fontsize=11)
    ax.set_title('Ridge: Evolución de Coeficientes', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Lasso coefficient paths
    ax = axes[1]
    for i in range(coef_lasso.shape[1]):
        ax.semilogx(alpha_values, coef_lasso[:, i], alpha=0.7, linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('Valor del Coeficiente', fontsize=11)
    ax.set_title('Lasso: Evolución de Coeficientes', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Norma L2 de coeficientes
    ax = axes[2]
    norm_ridge = np.linalg.norm(coef_ridge, axis=1)
    norm_lasso = np.linalg.norm(coef_lasso, axis=1)
    norm_ols = np.linalg.norm(coef_ols)
    norm_true = np.linalg.norm(true_coef)
    
    ax.semilogx(alpha_values, norm_ridge, label='Ridge', marker='o', linewidth=2)
    ax.semilogx(alpha_values, norm_lasso, label='Lasso', marker='s', linewidth=2)
    ax.axhline(y=norm_ols, color='red', linestyle='--', label='OLS', linewidth=2)
    ax.axhline(y=norm_true, color='green', linestyle='--', label='Coef. Verdaderos', linewidth=2)
    ax.set_xlabel('Alpha (λ)', fontsize=11)
    ax.set_ylabel('||w||₂', fontsize=11)
    ax.set_title('Norma L2 de los Coeficientes', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

# =============================================
# 5. EJECUCIÓN PRINCIPAL
# =============================================

def main():
    print("="*60)
    print("PROBLEMA 1: EFECTO DE LA REGULARIZACIÓN EN SESGO Y VARIANZA")
    print("="*60)
    
    # Parámetros de la simulación
    n_samples = 200
    n_features = 20
    noise_level = 1.0
    n_iterations = 50  # Número de iteraciones para estimar sesgo/varianza
    
    print(f"\nConfiguracion de la simulación:")
    print(f"- Número de muestras: {n_samples}")
    print(f"- Número de características: {n_features}")
    print(f"- Nivel de ruido: {noise_level}")
    print(f"- Iteraciones para estimación: {n_iterations}")
    
    # Generar datos sintéticos
    print("\nGenerando datos sintéticos...")
    X, y, true_coefficients = generate_synthetic_data(
        n_samples=n_samples, 
        n_features=n_features, 
        noise_level=noise_level
    )
    
    # Valores de alpha a evaluar (en escala logarítmica)
    alpha_values = np.logspace(-3, 2, 30)
    
    # Estimar sesgo y varianza
    print("\nEstimando sesgo y varianza para diferentes valores de alpha...")
    results_df = estimate_bias_variance(X, y, true_coefficients, alpha_values, n_iterations)
    
    # Analizar coeficientes
    print("\nAnalizando evolución de coeficientes...")
    coef_ridge, coef_lasso, coef_ols, true_coef = analyze_coefficients(X, y, true_coefficients, alpha_values)
    
    # Visualización
    print("\nGenerando visualizaciones...")
    fig1 = plot_bias_variance_tradeoff(results_df)
    plt.savefig('bias_variance_tradeoff.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    fig2 = plot_coefficient_paths(coef_ridge, coef_lasso, coef_ols, true_coef, alpha_values)
    plt.savefig('coefficient_paths.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Análisis de resultados
    print("\n" + "="*60)
    print("ANÁLISIS DE RESULTADOS")
    print("="*60)
    
    # Encontrar alpha óptimo para cada método
    idx_min_mse_ridge = results_df['mse_ridge'].idxmin()
    idx_min_mse_lasso = results_df['mse_lasso'].idxmin()
    
    print(f"\n1. RIDGE REGRESSION:")
    print(f"   - Alpha óptimo: {results_df.loc[idx_min_mse_ridge, 'alpha']:.4f}")
    print(f"   - MSE mínimo: {results_df.loc[idx_min_mse_ridge, 'mse_ridge']:.4f}")
    print(f"   - Sesgo² en óptimo: {results_df.loc[idx_min_mse_ridge, 'bias_ridge']:.4f}")
    print(f"   - Varianza en óptimo: {results_df.loc[idx_min_mse_ridge, 'variance_ridge']:.4f}")
    
    print(f"\n2. LASSO REGRESSION:")
    print(f"   - Alpha óptimo: {results_df.loc[idx_min_mse_lasso, 'alpha']:.4f}")
    print(f"   - MSE mínimo: {results_df.loc[idx_min_mse_lasso, 'mse_lasso']:.4f}")
    print(f"   - Sesgo² en óptimo: {results_df.loc[idx_min_mse_lasso, 'bias_lasso']:.4f}")
    print(f"   - Varianza en óptimo: {results_df.loc[idx_min_mse_lasso, 'variance_lasso']:.4f}")
    
    print(f"\n3. OLS (Sin regularización):")
    print(f"   - MSE: {results_df['mse_ols'].iloc[0]:.4f}")
    print(f"   - Sesgo²: {results_df['bias_ols'].iloc[0]:.4f}")
    print(f"   - Varianza: {results_df['variance_ols'].iloc[0]:.4f}")
    
    # Comparación de cambios
    print("\n" + "="*60)
    print("EFECTO DE LA REGULARIZACIÓN (α pequeño → α grande):")
    print("="*60)
    
    # Ridge
    bias_change_ridge = results_df['bias_ridge'].iloc[-1] - results_df['bias_ridge'].iloc[0]
    var_change_ridge = results_df['variance_ridge'].iloc[-1] - results_df['variance_ridge'].iloc[0]
    
    print(f"\nRidge:")
    print(f"  • Cambio en Sesgo²: {bias_change_ridge:+.4f} ({'AUMENTA' if bias_change_ridge > 0 else 'DISMINUYE'})")
    print(f"  • Cambio en Varianza: {var_change_ridge:+.4f} ({'AUMENTA' if var_change_ridge > 0 else 'DISMINUYE'})")
    
    # Lasso
    bias_change_lasso = results_df['bias_lasso'].iloc[-1] - results_df['bias_lasso'].iloc[0]
    var_change_lasso = results_df['variance_lasso'].iloc[-1] - results_df['variance_lasso'].iloc[0]
    
    print(f"\nLasso:")
    print(f"  • Cambio en Sesgo²: {bias_change_lasso:+.4f} ({'AUMENTA' if bias_change_lasso > 0 else 'DISMINUYE'})")
    print(f"  • Cambio en Varianza: {var_change_lasso:+.4f} ({'AUMENTA' if var_change_lasso > 0 else 'DISMINUYE'})")
    
    return results_df, coef_ridge, coef_lasso, coef_ols

if __name__ == "__main__":
    results_df, coef_ridge, coef_lasso, coef_ols = main()
