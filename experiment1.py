"""
Эксперимент 1: Интерполяция гладкой функции
"""

import numpy as np
import matplotlib.pyplot as plt
from methods import lagrange, newton, cubic_spline

# Тестовая функция
def test_function(x):
    return np.sin(x) + 0.5 * np.cos(2 * x)

# Параметры
x_nodes = np.linspace(0, 2 * np.pi, 8)
y_nodes = test_function(x_nodes)

x_fine = np.linspace(0, 2 * np.pi, 200)
y_exact = test_function(x_fine)

# Применяем методы
y_lagrange = lagrange(x_nodes, y_nodes, x_fine)
y_newton = newton(x_nodes, y_nodes, x_fine)
y_spline = cubic_spline(x_nodes, y_nodes, x_fine)

# График
plt.figure(figsize=(12, 7))
plt.plot(x_fine, y_exact, 'k-', label='Точная функция', linewidth=2.5)
plt.plot(x_nodes, y_nodes, 'ro', label='Узлы интерполяции', markersize=8, zorder=5)
plt.plot(x_fine, y_lagrange, 'b--', label='Полином Лагранжа', alpha=0.8, linewidth=1.5)
plt.plot(x_fine, y_newton, 'g:', label='Полином Ньютона', alpha=0.8, linewidth=2)
plt.plot(x_fine, y_spline, 'r-', label='Кубический сплайн', alpha=0.8, linewidth=1.5)

plt.xlabel('x', fontsize=13)
plt.ylabel('y', fontsize=13)
plt.title('Эксперимент 1: Интерполяция гладкой функции', fontsize=15, fontweight='bold')
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()

plt.savefig('experiment1.png', dpi=300, bbox_inches='tight')
print("✅ График сохранён: experiment1.png")
plt.close()
