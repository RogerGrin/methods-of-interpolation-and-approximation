"""
Модуль methods.py
Реализация методов интерполяции и аппроксимации
"""

import numpy as np

# МЕТОДЫ ИНТЕРПОЛЯЦИИ

# Интерполяционный многочлен Лагранжа
def lagrange(x_nodes, y_nodes, x):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    
    if len(x_nodes) != len(y_nodes):
        raise ValueError("Размеры массивов x_nodes и y_nodes должны совпадать")
    
    n = len(x_nodes)
    
    x = np.asarray(x)
    scalar_input = False
    if x.ndim == 0:
        x = x[None]
        scalar_input = True
    
    result = np.zeros_like(x, dtype=float)

    for i in range(n):
        term = np.ones_like(x, dtype=float) * y_nodes[i]
        for j in range(n):
            if i != j:
                term *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += term
    
    if scalar_input:
        return float(result[0])
    return result


# Построение таблицы разделённых разностей
def newton_divided_differences(x_nodes, y_nodes):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    n = len(x_nodes)
    
    table = np.zeros((n, n))
    table[:, 0] = y_nodes
    
    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / \
                         (x_nodes[i + j] - x_nodes[i])
    
    return table[0, :]


# Интерполяционный многочлен Ньютона
def newton(x_nodes, y_nodes, x):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    
    coef = newton_divided_differences(x_nodes, y_nodes)
    n = len(x_nodes)
    
    x = np.asarray(x)
    scalar_input = False
    if x.ndim == 0:
        x = x[None]
        scalar_input = True
    
    result = np.ones_like(x, dtype=float) * coef[0]
    term = np.ones_like(x, dtype=float)
    
    for i in range(1, n):
        term *= (x - x_nodes[i - 1])
        result += coef[i] * term
    
    if scalar_input:
        return float(result[0])
    return result


# Интерполяция кубическими сплайнами
# Примечание: использует естественные граничные условия S''(x_0) = S''(x_n) = 0
def cubic_spline(x_nodes, y_nodes, x):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    
    if not np.all(x_nodes[:-1] < x_nodes[1:]):
        raise ValueError("Узлы должны быть упорядочены по возрастанию")
    
    n = len(x_nodes) - 1
    h = np.diff(x_nodes)
    
    a = y_nodes.copy()
    
    alpha = np.zeros(n + 1)
    for i in range(1, n):
        alpha[i] = 3 / h[i] * (a[i + 1] - a[i]) - 3 / h[i - 1] * (a[i] - a[i - 1])
    
    l = np.ones(n + 1)
    mu = np.zeros(n + 1)
    z = np.zeros(n + 1)
    
    for i in range(1, n):
        l[i] = 2 * (x_nodes[i + 1] - x_nodes[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]
    
    c = np.zeros(n + 1)
    b = np.zeros(n)
    d = np.zeros(n)
    
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2 * c[j]) / 3
        d[j] = (c[j + 1] - c[j]) / (3 * h[j])
    
    x = np.asarray(x)
    scalar_input = False
    if x.ndim == 0:
        x = x[None]
        scalar_input = True
    
    result = np.zeros_like(x, dtype=float)
    
    for k, xval in enumerate(x):
        if xval <= x_nodes[0]:
            i = 0
        elif xval >= x_nodes[-1]:
            i = n - 1
        else:
            i = np.searchsorted(x_nodes, xval) - 1
            i = min(i, n - 1)
        
        dx = xval - x_nodes[i]
        result[k] = a[i] + b[i] * dx + c[i] * dx**2 + d[i] * dx**3
    
    if scalar_input:
        return float(result[0])
    return result


# Рациональная интерполяция
# Примечание: p — степень числителя, q — степень знаменателя, p + q + 1 = n
def rational_interpolation(x_nodes, y_nodes, x, p=2, q=2):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    n = len(x_nodes)
    
    if p + q + 1 != n:
        raise ValueError(f"Для {n} узлов требуется p + q + 1 = {n}, задано p={p}, q={q}")
    
    A_system = np.zeros((n, n))
    b_system = np.zeros(n)
    
    for i in range(n):
        xi = x_nodes[i]
        yi = y_nodes[i]
        
        for j in range(p + 1):
            A_system[i, j] = xi ** j
        
        for j in range(1, q + 1):
            A_system[i, p + j] = -yi * (xi ** j)
        
        b_system[i] = yi
    
    try:
        coeffs = np.linalg.solve(A_system, b_system)
    except np.linalg.LinAlgError:
        print("Предупреждение: система вырождена, используется полином Лагранжа")
        return lagrange(x_nodes, y_nodes, x)
    
    a_coeffs = coeffs[:p + 1]
    b_coeffs = np.concatenate(([1.0], coeffs[p + 1:]))
    
    x = np.asarray(x)
    scalar_input = False
    if x.ndim == 0:
        x = x[None]
        scalar_input = True
    
    result = np.zeros_like(x, dtype=float)
    
    for k, xval in enumerate(x):
        numerator = sum(a_coeffs[j] * (xval ** j) for j in range(p + 1))
        denominator = sum(b_coeffs[j] * (xval ** j) for j in range(q + 1))
        
        if abs(denominator) < 1e-10:
            result[k] = np.inf
        else:
            result[k] = numerator / denominator
    
    if scalar_input:
        return float(result[0])
    return result


# МЕТОДЫ АППРОКСИМАЦИИ

# Классический метод наименьших квадратов
def least_squares(x_nodes, y_nodes, degree):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    
    m = degree + 1
    
    A = np.vander(x_nodes, m, increasing=True)
    
    ATA = A.T @ A
    ATy = A.T @ y_nodes
    
    try:
        coeffs = np.linalg.solve(ATA, ATy)
    except np.linalg.LinAlgError:
        raise ValueError("Не удалось решить систему МНК (матрица вырождена)")
    
    def polynomial(x):
        x = np.asarray(x)
        scalar_input = False
        if x.ndim == 0:
            x = x[None]
            scalar_input = True
        
        result = sum(coeffs[j] * (x ** j) for j in range(m))
        
        if scalar_input:
            return float(result[0])
        return result
    
    return polynomial


# Взвешенный метод наименьших квадратов
def weighted_least_squares(x_nodes, y_nodes, weights, degree):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    
    m = degree + 1
    
    A = np.vander(x_nodes, m, increasing=True)
    
    W = np.diag(weights)
    
    ATWA = A.T @ W @ A
    ATWy = A.T @ W @ y_nodes
    
    coeffs = np.linalg.solve(ATWA, ATWy)
    
    def polynomial(x):
        x = np.asarray(x)
        scalar_input = False
        if x.ndim == 0:
            x = x[None]
            scalar_input = True
        
        result = sum(coeffs[j] * (x ** j) for j in range(m))
        
        if scalar_input:
            return float(result[0])
        return result
    
    return polynomial


# Регуляризованный метод наименьших квадратов
# Примечание: использует регуляризацию Тихонова, alpha — параметр регуляризации
def regularized_least_squares(x_nodes, y_nodes, degree, alpha=0.01):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    
    m = degree + 1
    
    A = np.vander(x_nodes, m, increasing=True)
    
    ATA = A.T @ A
    regularization = alpha * np.eye(m)
    ATy = A.T @ y_nodes
    
    coeffs = np.linalg.solve(ATA + regularization, ATy)
    
    def polynomial(x):
        x = np.asarray(x)
        scalar_input = False
        if x.ndim == 0:
            x = x[None]
            scalar_input = True
        
        result = sum(coeffs[j] * (x ** j) for j in range(m))
        
        if scalar_input:
            return float(result[0])
        return result
    
    return polynomial


# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

# Вычисление максимальной абсолютной погрешности
def max_error(y_exact, y_approx):
    return np.max(np.abs(np.asarray(y_exact) - np.asarray(y_approx)))


# Вычисление средней абсолютной погрешности
def mean_error(y_exact, y_approx):
    return np.mean(np.abs(np.asarray(y_exact) - np.asarray(y_approx)))