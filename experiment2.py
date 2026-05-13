"""
Эксперимент 2: Аппроксимация зашумлённых данных
"""

import numpy as np
import matplotlib.pyplot as plt
from methods import cubic_spline, least_squares, weighted_least_squares, regularized_least_squares, max_error, mean_error

np.random.seed(42)

# Истинная функция
def true_function(x):
    return x**2 - 2*x + 1

# Узлы и данные
x_nodes = np.linspace(-2, 2, 15)
y_true = true_function(x_nodes)

# Неравномерный шум (края хуже, центр лучше)
sigma_values = np.ones(15) * 0.5
sigma_values[0:5] = 0.8      # края — хуже точность
sigma_values[10:15] = 0.8
sigma_values[5:10] = 0.2     # центр — лучше точность

y_nodes = y_true + np.random.normal(0, 1, len(x_nodes)) * sigma_values

# Веса для взвешенного МНК
weights = 1 / (sigma_values ** 2)

# Детальная сетка для графика
x_fine = np.linspace(-2, 2, 200)
y_exact = true_function(x_fine)

# Применение методов
y_spline = cubic_spline(x_nodes, y_nodes, x_fine)

mnk_classic = least_squares(x_nodes, y_nodes, degree=2)
y_mnk = mnk_classic(x_fine)

mnk_weighted = weighted_least_squares(x_nodes, y_nodes, weights, degree=2)
y_weighted = mnk_weighted(x_fine)

mnk_reg = regularized_least_squares(x_nodes, y_nodes, degree=8, alpha=0.1)
y_reg = mnk_reg(x_fine)

# Вывод таблицы погрешностей (с максимальной и средней)
print("Таблица 2.2 - Погрешности аппроксимации для эксперимента 2")
print("-" * 80)
print(f"{'Метод':<45} {'Макс. погрешность':<20} {'Средн. погрешность':<15}")
print("-" * 80)
print(f"{'Сплайн (интерполяция)':<45} {max_error(y_exact, y_spline):<20.4f} {mean_error(y_exact, y_spline):<15.4f}")
print(f"{'МНК классический (степень 2)':<45} {max_error(y_exact, y_mnk):<20.4f} {mean_error(y_exact, y_mnk):<15.4f}")
print(f"{'МНК взвешенный (степень 2)':<45} {max_error(y_exact, y_weighted):<20.4f} {mean_error(y_exact, y_weighted):<15.4f}")
print(f"{'МНК регуляризованный (степень 8)':<45} {max_error(y_exact, y_reg):<20.4f} {mean_error(y_exact, y_reg):<15.4f}")
print("-" * 80)

# Построение графика
plt.figure(figsize=(12, 7))
plt.plot(x_fine, y_exact, 'k-', label='Истинная функция y=x²−2x+1', linewidth=2.5, zorder=3)
plt.plot(x_nodes, y_nodes, 'ro', label='Зашумлённые данные', markersize=7, alpha=0.6, zorder=4)
plt.plot(x_fine, y_spline, 'b--', label='Сплайн (улавливает шум)', alpha=0.8, linewidth=1.5)
plt.plot(x_fine, y_mnk, 'g-', label='МНК классический (степень 2)', linewidth=2.5, zorder=2)
plt.plot(x_fine, y_weighted, 'c-', label='МНК взвешенный (степень 2)', linewidth=2, alpha=0.7)
plt.plot(x_fine, y_reg, 'm-', label='МНК регуляризованный (степень 8, α=0.1)', linewidth=2, alpha=0.7)

plt.xlabel('x', fontsize=13)
plt.ylabel('y', fontsize=13)
plt.title('Эксперимент 2: Аппроксимация зашумлённых данных', fontsize=15, fontweight='bold')
plt.legend(fontsize=9, loc='upper center')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()

plt.savefig('experiment2.png', dpi=300, bbox_inches='tight')
print("\nГрафик сохранен: experiment2.png\n")
plt.close()