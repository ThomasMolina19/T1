"""
Problema 2: ¿Por qué la regularización Lasso puede usarse para seleccionar variables?
Aprendizaje Automático - Universidad Nacional de Colombia
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LinearRegression, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Configuración para reproducibilidad y visualización
np.random.seed(42)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# =============================================
# 1. GENERACIÓN DE DATOS CON RELACIÓN DISPERSA
# =============================================

def generate_sparse_data(n_samples=200, n_features=30, n_informative=8, 
                         correlation_strength=0.7, noise_level=0.5):
    """
    Genera datos con relación lineal dispersa y correlación entre predictores.
    
    Parámetros:
    - n_samples: número de muestras
    - n_features: número total de características
    - n_informative: número de características verdaderamente informativas
    - correlation_strength: fuerza de la correlación entre grupos de variables
    - noise_level: nivel de ruido en la variable objetivo
    """
    
    # Generar matriz de características base
    X = np.random.randn(n_samples, n_features)
    
    # Introducir correlación entre grupos de variables
    # Esto simula un escenario realista donde las variables están correlacionadas
    n_groups = 5  # Número de grupos correlacionados
    group_size = n_features // n_groups
    
    for g in range(n_groups):
        start_idx = g * group_size
        end_idx = min(start_idx + group_size, n_features)
        
        # Generar variable latente para el grupo
        latent = np.random.randn(n_samples, 1)
        
        # Hacer que las variables del grupo dependan de la variable latente
        for j in range(start_idx, end_idx):
            X[:, j] = correlation_strength * latent.ravel() + \
                     np.sqrt(1 - correlation_strength**2) * X[:, j]
    
    # Generar coeficientes verdaderos (dispersos)
    true_coefficients = np.zeros(n_features)
    
    # Seleccionar aleatoriamente las características informativas
    informative_indices = np.random.choice(n_features, n_informative, replace=False)
    
    # Asignar valores a los coeficientes informativos
    # Algunos grandes, otros pequeños para simular diferentes importancias
    for i, idx in enumerate(informative_indices):
        if i < n_informative // 2:
            # Coeficientes grandes (señales fuertes)
            true_coefficients[idx] = np.random.choice([-1, 1]) * np.random.uniform(2, 5)
        else:
            # Coeficientes pequeños (señales débiles)
            true_coefficients[idx] = np.random.choice([-1, 1]) * np.random.uniform(0.5, 1.5)
    
    # Generar variable objetivo
    y = X @ true_coefficients + np.random.randn(n_samples) * noise_level
    
    # Calcular correlación entre variables
    correlation_matrix = np.corrcoef(X.T)
    
    return X, y, true_coefficients, informative_indices, correlation_matrix

# =============================================
# 2. ANÁLISIS DE TRAYECTORIAS DE COEFICIENTES
# =============================================

def analyze_lasso_paths(X, y, true_coefficients, informative_indices, alpha_values):
    """
    Analiza cómo Lasso induce esparcidad al variar el parámetro de regularización.
    """
    
    # Estandarizar datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Almacenar resultados
    lasso_coefs = []
    ols_coefs = None
    n_selected_vars = []
    
    # OLS (sin regularización)
    ols = LinearRegression()
    ols.fit(X_scaled, y)
    ols_coefs = ols.coef_
    
    # Para cada valor de alpha
    for alpha in tqdm(alpha_values, desc="Calculando trayectorias Lasso"):
        lasso = Lasso(alpha=alpha, max_iter=5000, random_state=42)
        lasso.fit(X_scaled, y)
        lasso_coefs.append(lasso.coef_)
        n_selected_vars.append(np.sum(np.abs(lasso.coef_) > 1e-6))
    
    lasso_coefs = np.array(lasso_coefs)
    
    return lasso_coefs, ols_coefs, n_selected_vars

# =============================================
# 3. EVALUACIÓN DE DESEMPEÑO Y ESTABILIDAD
# =============================================

def evaluate_selection_stability(X, y, true_coefficients, informative_indices, 
                                alpha_values, n_bootstrap=30):
    """
    Evalúa la estabilidad de la selección de variables usando bootstrap.
    También evalúa el desempeño fuera de muestra.
    """
    
    n_features = X.shape[1]
    selection_frequency = np.zeros((len(alpha_values), n_features))
    test_scores = {alpha: [] for alpha in alpha_values}
    
    # Bootstrap para evaluar estabilidad
    for boot_iter in tqdm(range(n_bootstrap), desc="Bootstrap para estabilidad"):
        # Resamplear con reemplazo
        indices = np.random.choice(len(X), len(X), replace=True)
        X_boot = X[indices]
        y_boot = y[indices]
        
        # Split train-test
        X_train, X_test, y_train, y_test = train_test_split(
            X_boot, y_boot, test_size=0.3, random_state=boot_iter
        )
        
        # Estandarizar
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Para cada alpha
        for i, alpha in enumerate(alpha_values):
            lasso = Lasso(alpha=alpha, max_iter=5000, random_state=42)
            lasso.fit(X_train_scaled, y_train)
            
            # Registrar variables seleccionadas
            selected = np.abs(lasso.coef_) > 1e-6
            selection_frequency[i, selected] += 1
            
            # Evaluar desempeño
            y_pred = lasso.predict(X_test_scaled)
            test_scores[alpha].append(mean_squared_error(y_test, y_pred))
    
    # Normalizar frecuencias
    selection_frequency /= n_bootstrap
    
    # Calcular MSE promedio para cada alpha
    avg_test_mse = [np.mean(test_scores[alpha]) for alpha in alpha_values]
    std_test_mse = [np.std(test_scores[alpha]) for alpha in alpha_values]
    
    return selection_frequency, avg_test_mse, std_test_mse

# =============================================
# 4. ANÁLISIS DE PRECISIÓN EN LA SELECCIÓN
# =============================================

def analyze_selection_accuracy(selection_frequency, informative_indices, threshold=0.5):
    """
    Analiza qué tan bien Lasso identifica las variables verdaderamente informativas.
    """
    n_alphas, n_features = selection_frequency.shape
    
    true_positives = []
    false_positives = []
    false_negatives = []
    precision = []
    recall = []
    f1_score = []
    
    for i in range(n_alphas):
        # Variables seleccionadas con frecuencia > threshold
        selected = selection_frequency[i, :] > threshold
        
        # Calcular métricas
        tp = np.sum(selected[informative_indices])
        fp = np.sum(selected) - tp
        fn = len(informative_indices) - tp
        
        true_positives.append(tp)
        false_positives.append(fp)
        false_negatives.append(fn)
        
        # Precision, Recall y F1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        
        precision.append(prec)
        recall.append(rec)
        f1_score.append(f1)
    
    return {
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }

# =============================================
# 5. VISUALIZACIÓN
# =============================================

def plot_lasso_analysis(lasso_coefs, ols_coefs, true_coefficients, informative_indices,
                        n_selected_vars, alpha_values, selection_frequency, 
                        avg_test_mse, selection_metrics):
    """
    Crea visualizaciones completas del análisis de Lasso.
    """
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Trayectorias de coeficientes
    ax1 = fig.add_subplot(gs[0, :2])
    n_features = lasso_coefs.shape[1]
    
    for j in range(n_features):
        if j in informative_indices:
            # Resaltar variables verdaderamente informativas
            ax1.semilogx(alpha_values, lasso_coefs[:, j], linewidth=2.5, alpha=0.9)
        else:
            # Variables no informativas en gris
            ax1.semilogx(alpha_values, lasso_coefs[:, j], color='gray', 
                        linewidth=0.8, alpha=0.3)
    
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Alpha (λ)', fontsize=11)
    ax1.set_ylabel('Valor del Coeficiente', fontsize=11)
    ax1.set_title('Trayectorias de Coeficientes Lasso (colores = variables informativas)', 
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(alpha_values[-1], alpha_values[0])
    
    # 2. Número de variables seleccionadas
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.semilogx(alpha_values, n_selected_vars, marker='o', linewidth=2, markersize=4)
    ax2.axhline(y=len(informative_indices), color='red', linestyle='--', 
                label=f'Variables verdaderas ({len(informative_indices)})', linewidth=2)
    ax2.fill_between(alpha_values, 0, n_selected_vars, alpha=0.3)
    ax2.set_xlabel('Alpha (λ)', fontsize=11)
    ax2.set_ylabel('# Variables Seleccionadas', fontsize=11)
    ax2.set_title('Esparcidad Inducida por Lasso', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(alpha_values[-1], alpha_values[0])
    
    # 3. Comparación OLS vs Lasso
    ax3 = fig.add_subplot(gs[1, 0])
    
    # Preparar datos para comparación
    best_alpha_idx = np.argmin(avg_test_mse)
    best_lasso_coefs = lasso_coefs[best_alpha_idx]
    
    x_pos = np.arange(n_features)
    width = 0.35
    
    # Crear barras
    bars1 = ax3.bar(x_pos - width/2, ols_coefs, width, label='OLS', alpha=0.7)
    bars2 = ax3.bar(x_pos + width/2, best_lasso_coefs, width, label='Lasso (óptimo)', alpha=0.7)
    
    # Marcar variables verdaderas
    for idx in informative_indices:
        ax3.axvline(x=idx, color='red', alpha=0.2, linestyle='--', linewidth=1)
    
    ax3.set_xlabel('Índice de Variable', fontsize=11)
    ax3.set_ylabel('Valor del Coeficiente', fontsize=11)
    ax3.set_title('OLS vs Lasso: Coeficientes', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Heatmap de frecuencia de selección
    ax4 = fig.add_subplot(gs[1, 1:])
    
    # Ordenar variables por frecuencia de selección promedio
    avg_selection = np.mean(selection_frequency, axis=0)
    sorted_indices = np.argsort(avg_selection)[::-1]
    
    # Crear heatmap
    im = ax4.imshow(selection_frequency[:, sorted_indices].T, aspect='auto', 
                    cmap='YlOrRd', vmin=0, vmax=1, interpolation='nearest')
    
    # Marcar variables informativas
    for i, idx in enumerate(sorted_indices):
        if idx in informative_indices:
            ax4.text(-1, i, '*', fontsize=14, color='blue', ha='center', va='center')
    
    ax4.set_xlabel('Índice de Alpha', fontsize=11)
    ax4.set_ylabel('Variables (ordenadas por frecuencia)', fontsize=11)
    ax4.set_title('Estabilidad de Selección ( = variables verdaderas)', 
                  fontsize=12, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('Frecuencia de Selección', fontsize=10)
    
    # 5. MSE fuera de muestra
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.semilogx(alpha_values, avg_test_mse, marker='o', linewidth=2, markersize=4)
    ax5.fill_between(alpha_values, 
                     np.array(avg_test_mse) - np.array(selection_metrics['std_mse']),
                     np.array(avg_test_mse) + np.array(selection_metrics['std_mse']),
                     alpha=0.3)
    ax5.axvline(x=alpha_values[best_alpha_idx], color='red', linestyle='--', 
                label=f'Alpha óptimo: {alpha_values[best_alpha_idx]:.4f}')
    ax5.set_xlabel('Alpha (λ)', fontsize=11)
    ax5.set_ylabel('MSE Test', fontsize=11)
    ax5.set_title('Desempeño Fuera de Muestra', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(alpha_values[-1], alpha_values[0])
    
    # 6. Métricas de selección
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.semilogx(alpha_values, selection_metrics['precision'], 
                label='Precisión', marker='o', linewidth=2)
    ax6.semilogx(alpha_values, selection_metrics['recall'], 
                label='Recall', marker='s', linewidth=2)
    ax6.semilogx(alpha_values, selection_metrics['f1_score'], 
                label='F1-Score', marker='^', linewidth=2, linestyle='--')
    ax6.set_xlabel('Alpha (λ)', fontsize=11)
    ax6.set_ylabel('Score', fontsize=11)
    ax6.set_title('Calidad de Selección de Variables', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim([0, 1.05])
    ax6.set_xlim(alpha_values[-1], alpha_values[0])
    
    # 7. Norma L1 vs L2
    ax7 = fig.add_subplot(gs[2, 2])
    l1_norm = np.sum(np.abs(lasso_coefs), axis=1)
    l2_norm = np.sum(lasso_coefs**2, axis=1)
    l1_norm_ols = np.sum(np.abs(ols_coefs))
    l2_norm_ols = np.sum(ols_coefs**2)
    l1_norm_true = np.sum(np.abs(true_coefficients))
    l2_norm_true = np.sum(true_coefficients**2)
    
    ax7.semilogx(alpha_values, l1_norm, label='||w||₁ (Lasso)', 
                marker='o', linewidth=2)
    ax7.semilogx(alpha_values, l2_norm, label='||w||₂² (Lasso)', 
                marker='s', linewidth=2)
    ax7.axhline(y=l1_norm_ols, color='blue', linestyle='--', alpha=0.5,
                label=f'||w||₁ OLS: {l1_norm_ols:.2f}')
    ax7.axhline(y=l1_norm_true, color='green', linestyle='--', alpha=0.5,
                label=f'||w||₁ Verdadero: {l1_norm_true:.2f}')
    ax7.set_xlabel('Alpha (λ)', fontsize=11)
    ax7.set_ylabel('Norma', fontsize=11)
    ax7.set_title('Evolución de Normas L1 y L2', fontsize=12, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)
    ax7.set_xlim(alpha_values[-1], alpha_values[0])
    
    plt.suptitle('Análisis Completo: Lasso para Selección de Variables', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    return fig

def plot_geometric_interpretation():
    """
    Visualización geométrica de por qué L1 produce esparcidad.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Configuración común
    theta = np.linspace(0, 2*np.pi, 100)
    
    # L2 (Ridge)
    ax = axes[0]
    
    # Constraint region (círculo para L2)
    r_l2 = 1
    x_l2 = r_l2 * np.cos(theta)
    y_l2 = r_l2 * np.sin(theta)
    ax.fill(x_l2, y_l2, alpha=0.3, color='blue', label='Región factible L2')
    ax.plot(x_l2, y_l2, 'b-', linewidth=2)
    
    # Contornos de la función de pérdida (elipses)
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    
    # Centro de las elipses (mínimo sin restricción)
    center_x, center_y = 1.5, 1.2
    Z = (X - center_x)**2 + 0.5*(Y - center_y)**2
    
    contours = ax.contour(X, Y, Z, levels=10, colors='gray', alpha=0.5)
    ax.clabel(contours, inline=True, fontsize=8)
    
    # Solución Ridge (tangencia)
    # Aproximación visual
    sol_x, sol_y = 0.7, 0.6
    ax.plot(sol_x, sol_y, 'ro', markersize=10, label='Solución Ridge')
    ax.plot(center_x, center_y, 'g*', markersize=15, label='Mínimo sin restricción')
    
    ax.set_xlabel('w₁', fontsize=12)
    ax.set_ylabel('w₂', fontsize=12)
    ax.set_title('Ridge (L2): No induce esparcidad', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    
    # L1 (Lasso)
    ax = axes[1]
    
    # Constraint region (diamante para L1)
    r_l1 = 1
    x_l1 = np.array([r_l1, 0, -r_l1, 0, r_l1])
    y_l1 = np.array([0, r_l1, 0, -r_l1, 0])
    ax.fill(x_l1, y_l1, alpha=0.3, color='red', label='Región factible L1')
    ax.plot(x_l1, y_l1, 'r-', linewidth=2)
    
    # Contornos de la función de pérdida
    contours = ax.contour(X, Y, Z, levels=10, colors='gray', alpha=0.5)
    ax.clabel(contours, inline=True, fontsize=8)
    
    # Solución Lasso (esquina - esparcidad)
    sol_x, sol_y = 1.0, 0.0
    ax.plot(sol_x, sol_y, 'ro', markersize=10, label='Solución Lasso (w₂=0)')
    ax.plot(center_x, center_y, 'g*', markersize=15, label='Mínimo sin restricción')
    
    ax.set_xlabel('w₁', fontsize=12)
    ax.set_ylabel('w₂', fontsize=12)
    ax.set_title('Lasso (L1): Induce esparcidad en esquinas', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    
    plt.suptitle('Interpretación Geométrica: ¿Por qué L1 produce esparcidad?', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig

# =============================================
# 6. EJECUCIÓN PRINCIPAL
# =============================================

def main():
    print("="*70)
    print("PROBLEMA 2: ¿POR QUÉ LASSO PUEDE USARSE PARA SELECCIÓN DE VARIABLES?")
    print("="*70)
    
    # Parámetros de la simulación
    n_samples = 300
    n_features = 40
    n_informative = 10
    correlation_strength = 0.6
    noise_level = 0.8
    
    print(f"\nConfiguración de la simulación:")
    print(f"- Número de muestras: {n_samples}")
    print(f"- Número total de características: {n_features}")
    print(f"- Características verdaderamente informativas: {n_informative}")
    print(f"- Fuerza de correlación entre variables: {correlation_strength}")
    print(f"- Nivel de ruido: {noise_level}")
    
    # Generar datos con relación dispersa
    print("\nGenerando datos con relación dispersa...")
    X, y, true_coefficients, informative_indices, correlation_matrix = generate_sparse_data(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        correlation_strength=correlation_strength,
        noise_level=noise_level
    )
    
    print(f"\nCaracterísticas informativas (índices): {sorted(informative_indices)}")
    print(f"Valores de coeficientes informativos:")
    for idx in sorted(informative_indices):
        print(f"  - Variable {idx}: {true_coefficients[idx]:.3f}")
    
    # Valores de alpha a evaluar
    alpha_values = np.logspace(-3, 0.5, 50)
    
    # Análisis de trayectorias
    print("\nAnalizando trayectorias de coeficientes...")
    lasso_coefs, ols_coefs, n_selected_vars = analyze_lasso_paths(
        X, y, true_coefficients, informative_indices, alpha_values
    )
    
    # Evaluación de estabilidad y desempeño
    print("\nEvaluando estabilidad de selección con bootstrap...")
    selection_frequency, avg_test_mse, std_test_mse = evaluate_selection_stability(
        X, y, true_coefficients, informative_indices, alpha_values, n_bootstrap=30
    )
    
    # Análisis de precisión en la selección
    print("\nAnalizando precisión de la selección...")
    selection_metrics = analyze_selection_accuracy(
        selection_frequency, informative_indices, threshold=0.5
    )
    selection_metrics['std_mse'] = std_test_mse
    
    # Encontrar alpha óptimo
    best_alpha_idx = np.argmin(avg_test_mse)
    best_alpha = alpha_values[best_alpha_idx]
    
    print("\n" + "="*70)
    print("RESULTADOS DEL ANÁLISIS")
    print("="*70)
    
    # 1. Comparación OLS vs Lasso
    print("\n1. COMPARACIÓN OLS vs LASSO:")
    print(f"   OLS:")
    print(f"   - Coeficientes no-cero: {np.sum(np.abs(ols_coefs) > 1e-6)}/{n_features}")
    print(f"   - Norma L1: {np.sum(np.abs(ols_coefs)):.3f}")
    print(f"   - Norma L2: {np.sqrt(np.sum(ols_coefs**2)):.3f}")
    
    print(f"\n   Lasso (α óptimo = {best_alpha:.4f}):")
    best_lasso_coefs = lasso_coefs[best_alpha_idx]
    print(f"   - Coeficientes no-cero: {np.sum(np.abs(best_lasso_coefs) > 1e-6)}/{n_features}")
    print(f"   - Norma L1: {np.sum(np.abs(best_lasso_coefs)):.3f}")
    print(f"   - Norma L2: {np.sqrt(np.sum(best_lasso_coefs**2)):.3f}")
    
    # 2. Calidad de la selección
    print("\n2. CALIDAD DE LA SELECCIÓN DE VARIABLES:")
    print(f"   En α óptimo:")
    print(f"   - Precisión: {selection_metrics['precision'][best_alpha_idx]:.3f}")
    print(f"   - Recall: {selection_metrics['recall'][best_alpha_idx]:.3f}")
    print(f"   - F1-Score: {selection_metrics['f1_score'][best_alpha_idx]:.3f}")
    print(f"   - Variables correctamente identificadas: {selection_metrics['true_positives'][best_alpha_idx]}/{n_informative}")
    print(f"   - Falsas selecciones: {selection_metrics['false_positives'][best_alpha_idx]}")
    
    # 3. Desempeño predictivo
    print("\n3. DESEMPEÑO FUERA DE MUESTRA:")
    print(f"   MSE Test en α óptimo: {avg_test_mse[best_alpha_idx]:.3f} ± {std_test_mse[best_alpha_idx]:.3f}")
    
    # 4. Análisis de esparcidad
    print("\n4. INDUCCIÓN DE ESPARCIDAD:")
    print(f"   - Con α muy pequeño (≈0): {n_selected_vars[0]} variables")
    print(f"   - Con α óptimo: {n_selected_vars[best_alpha_idx]} variables")
    print(f"   - Con α grande: {n_selected_vars[-1]} variables")
    
    # Visualizaciones
    print("\nGenerando visualizaciones...")
    
    # Visualización principal
    fig1 = plot_lasso_analysis(
        lasso_coefs, ols_coefs, true_coefficients, informative_indices,
        n_selected_vars, alpha_values, selection_frequency,
        avg_test_mse, selection_metrics
    )
    plt.savefig('lasso_selection_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Interpretación geométrica
    fig2 = plot_geometric_interpretation()
    plt.savefig('geometric_interpretation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Análisis de correlación
    fig3, ax = plt.subplots(figsize=(10, 8))
    
    # Ordenar variables por si son informativas o no
    sorted_idx = list(sorted(informative_indices)) + \
                 [i for i in range(n_features) if i not in informative_indices]
    
    # Reordenar matriz de correlación
    reordered_corr = correlation_matrix[sorted_idx][:, sorted_idx]
    
    # Heatmap de correlación
    im = ax.imshow(reordered_corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    
    # Líneas para separar variables informativas
    ax.axhline(y=n_informative-0.5, color='green', linewidth=2)
    ax.axvline(x=n_informative-0.5, color='green', linewidth=2)
    
    ax.set_xlabel('Índice de Variable', fontsize=11)
    ax.set_ylabel('Índice de Variable', fontsize=11)
    ax.set_title('Matriz de Correlación (primeras 10 = informativas)', 
                 fontsize=12, fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Correlación')
    plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return {
        'X': X, 
        'y': y, 
        'true_coefficients': true_coefficients,
        'informative_indices': informative_indices,
        'lasso_coefs': lasso_coefs,
        'selection_frequency': selection_frequency,
        'best_alpha': best_alpha
    }

if __name__ == "__main__":
    results = main()