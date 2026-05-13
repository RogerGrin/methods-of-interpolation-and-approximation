"""
Эксперимент 1: Интерполяция гладкой функции
"""

import numpy as np
import matplotlib.pyplot as plt
from methods import lagrange, newton, cubic_spline, rational_interpolation, max_error, mean_error

# Тестовая функция
def test_function(x):
    return np.sin(x) + 0.5 * np.cos(2 * x)

# Узлы интерполяции
x_nodes = np.linspace(0, 2 * np.pi, 8)
y_nodes = test_function(x_nodes)

# Детальная сетка для графика
x_fine = np.linspace(0, 2 * np.pi, 200)
y_exact = test_function(x_fine)

# Применение методов интерполяции
y_lagrange = lagrange(x_nodes, y_nodes, x_fine)
y_newton = newton(x_nodes, y_nodes, x_fine)
y_spline = cubic_spline(x_nodes, y_nodes, x_fine)

try:
    y_rational = rational_interpolation(x_nodes, y_nodes, x_fine, p=4, q=3)
    rational_works = True
except:
    rational_works = False
    y_rational = np.zeros_like(x_fine)

# Вывод таблицы погрешностей
print("Таблица 2.1 - Погрешности интерполяции для эксперимента 1")
print("-" * 70)
print(f"{'Метод':<30} {'Макс. погрешность':<20} {'Средн. погрешность':<20}")
print("-" * 70)
print(f"{'Полином Лагранжа':<30} {max_error(y_exact, y_lagrange):<20.6f} {mean_error(y_exact, y_lagrange):<20.6f}")
print(f"{'Полином Ньютона':<30} {max_error(y_exact, y_newton):<20.6f} {mean_error(y_exact, y_newton):<20.6f}")
print(f"{'Кубический сплайн':<30} {max_error(y_exact, y_spline):<20.6f} {mean_error(y_exact, y_spline):<20.6f}")
if rational_works:
    print(f"{'Рациональная (4/3)':<30} {max_error(y_exact, y_rational):<20.6f} {mean_error(y_exact, y_rational):<20.6f}")
else:
    print(f"{'Рациональная (4/3)':<30} {'неустойчива':<20} {'—':<20}")
print("-" * 70)

# Построение графика
plt.figure(figsize=(12, 7))
plt.plot(x_fine, y_exact, 'k-', label='Точная функция', linewidth=2.5)
plt.plot(x_nodes, y_nodes, 'ro', label='Узлы интерполяции', markersize=8, zorder=5)
plt.plot(x_fine, y_lagrange, 'b--', label='Полином Лагранжа', alpha=0.8, linewidth=1.5)
plt.plot(x_fine, y_newton, 'g:', label='Полином Ньютона', alpha=0.8, linewidth=2)
plt.plot(x_fine, y_spline, 'r-', label='Кубический сплайн', alpha=0.8, linewidth=1.5)
if rational_works:
    plt.plot(x_fine, y_rational, 'm-.', label='Рациональная интерполяция (4/3)', alpha=0.8, linewidth=1.5)

plt.xlabel('x', fontsize=13)
plt.ylabel('y', fontsize=13)
plt.title('Эксперимент 1: Интерполяция гладкой функции', fontsize=15, fontweight='bold')
plt.legend(fontsize=10, loc='upper right')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()

plt.savefig('experiment1.png', dpi=300, bbox_inches='tight')
print("\nГрафик сохранен: experiment1.png\n")
plt.close()