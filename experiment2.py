# Эксперимент 2: Функции с шумом

import numpy as np
import matplotlib.pyplot as plt
from methods import cubic_spline, least_squares, regularized_least_squares, mean_error

np.random.seed(42)

def true_function(x):
    return x**2 - 2*x + 1

x_nodes = np.linspace(-2, 2, 15)
y_true = true_function(x_nodes)
y_nodes = y_true + np.random.normal(0, 0.3, len(x_nodes))

x_fine = np.linspace(-2, 2, 200)
y_exact = true_function(x_fine)

y_spline = cubic_spline(x_nodes, y_nodes, x_fine)

mnk_classic = least_squares(x_nodes, y_nodes, degree=2)
y_mnk = mnk_classic(x_fine)

mnk_reg = regularized_least_squares(x_nodes, y_nodes, degree=8, alpha=0.1)
y_reg = mnk_reg(x_fine)

print("Таблица 2.2 - Погрешности аппроксимации для эксперимента 2")
print("-" * 65)
print(f"{'Метод':<40} {'Средняя погрешность':<25}")
print("-" * 65)
print(f"{'Сплайн (интерполяция)':<40} {mean_error(y_exact, y_spline):<25.4f}")
print(f"{'МНК классический (степень 2)':<40} {mean_error(y_exact, y_mnk):<25.4f}")
print(f"{'МНК регуляризованный (степень 8)':<40} {mean_error(y_exact, y_reg):<25.4f}")
print("-" * 65)

plt.figure(figsize=(12, 7))
plt.plot(x_fine, y_exact, 'k-', label='Истинная функция y=x²−2x+1', linewidth=2.5, zorder=3)
plt.plot(x_nodes, y_nodes, 'ro', label='Зашумлённые данные', markersize=7, alpha=0.6, zorder=4)
plt.plot(x_fine, y_spline, 'b--', label='Сплайн (улавливает шум)', alpha=0.8, linewidth=1.5)
plt.plot(x_fine, y_mnk, 'g-', label='МНК классический (степень 2)', linewidth=2.5, zorder=2)
plt.plot(x_fine, y_reg, 'm-', label='МНК регуляризованный (степень 8, α=0.1)', linewidth=2, alpha=0.7)

plt.xlabel('x', fontsize=13)
plt.ylabel('y', fontsize=13)
plt.title('Эксперимент 2: Аппроксимация зашумлённых данных', fontsize=15, fontweight='bold')
plt.legend(fontsize=10, loc='upper center')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()

plt.savefig('experiment2.png', dpi=300, bbox_inches='tight')
print("\nГрафик сохранен: experiment2.png\n")
plt.close()