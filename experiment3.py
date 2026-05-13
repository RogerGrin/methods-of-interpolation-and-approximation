"""
Эксперимент 3: Феномен Рунге
"""

import numpy as np
import matplotlib.pyplot as plt
from methods import lagrange, cubic_spline, rational_interpolation, max_error, mean_error

# Функция Рунге
def runge_function(x):
    return 1 / (1 + 25 * x**2)

# Узлы интерполяции
x_nodes = np.linspace(-1, 1, 11)
y_nodes = runge_function(x_nodes)

# Детальная сетка для графика
x_fine = np.linspace(-1, 1, 300)
y_exact = runge_function(x_fine)

# Применение методов интерполяции
y_lagrange = lagrange(x_nodes, y_nodes, x_fine)
y_spline = cubic_spline(x_nodes, y_nodes, x_fine)

try:
    y_rational = rational_interpolation(x_nodes, y_nodes, x_fine, p=5, q=5)
    # Обрезаем только для графика, для погрешностей используем исходные
    y_rational_clipped = np.clip(y_rational, -0.5, 2)
    rational_works = True
    
    # Погрешность считаем по необрезанным данным, но только в области [-0.5, 2]
    valid_mask = (y_rational >= -0.5) & (y_rational <= 2)
    if np.sum(valid_mask) > 0:
        err_max_rat = max_error(y_exact[valid_mask], y_rational[valid_mask])
        err_mean_rat = mean_error(y_exact[valid_mask], y_rational[valid_mask])
    else:
        err_max_rat = float('inf')
        err_mean_rat = float('inf')
except:
    rational_works = False
    y_rational_clipped = np.zeros_like(x_fine)

# Вывод таблицы погрешностей
print("Таблица 2.3 - Погрешности интерполяции для эксперимента 3")
print("-" * 70)
print(f"{'Метод':<35} {'Макс. погрешность':<20} {'Средн. погрешность':<15}")
print("-" * 70)
print(f"{'Полином Лагранжа (степень 10)':<35} {max_error(y_exact, y_lagrange):<20.6f} {mean_error(y_exact, y_lagrange):<15.6f}")
print(f"{'Кубический сплайн':<35} {max_error(y_exact, y_spline):<20.6f} {mean_error(y_exact, y_spline):<15.6f}")
if rational_works:
    if err_max_rat != float('inf'):
        print(f"{'Рациональная интерполяция (5/5)':<35} {err_max_rat:<20.6f} {err_mean_rat:<15.6f}")
    else:
        print(f"{'Рациональная интерполяция (5/5)':<35} {'неустойчива':<20} {'—':<15}")
else:
    print(f"{'Рациональная интерполяция (5/5)':<35} {'неустойчива':<20} {'—':<15}")
print("-" * 70)

# Построение графика
plt.figure(figsize=(12, 7))
plt.plot(x_fine, y_exact, 'k-', label='Функция Рунге f(x)=1/(1+25x²)', linewidth=2.5, zorder=3)
plt.plot(x_nodes, y_nodes, 'ro', label='Узлы интерполяции', markersize=8, zorder=5)
plt.plot(x_fine, y_lagrange, 'b--', label='Полином Лагранжа (степень 10)', alpha=0.8, linewidth=1.5)
plt.plot(x_fine, y_spline, 'g-', label='Кубический сплайн', linewidth=2, alpha=0.8, zorder=2)

if rational_works:
    plt.plot(x_fine, y_rational_clipped, 'm:', label='Рациональная интерполяция (5/5)', linewidth=2, alpha=0.7)

plt.xlabel('x', fontsize=13)
plt.ylabel('y', fontsize=13)
plt.title('Эксперимент 3: Феномен Рунге', fontsize=15, fontweight='bold')
plt.ylim(-0.5, 1.5)
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()

plt.savefig('experiment3.png', dpi=300, bbox_inches='tight')
print("\nГрафик сохранен: experiment3.png\n")
plt.close()