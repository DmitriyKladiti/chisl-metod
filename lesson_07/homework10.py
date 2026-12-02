import numpy as np

def print_augmented(A, b, title=""):
    """Печатает расширенную матрицу [A | b]."""
    if title:
        print(f"\n{title}")
    n = len(A)
    for i in range(n):
        row = "  ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")


def gauss_solve(A, b, verbose=True, eps=1e-12, diag = True):
    """
    Решает СЛАУ Ax = b методом Гаусса с частичным выбором ведущего элемента.
    Возвращает вектор решения x.
    """
    A = [row[:] for row in A]   # копия, чтобы не портить исходную матрицу
    b = b[:]
    n = len(A)

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    # ── Прямой ход ──────────────────────────────────────────
    for k in range(n):
        # 1. Выбор ведущего элемента: ищем максимум по модулю в столбце k
        if(diag == True): # pivoting
            pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
            if abs(A[pivot][k]) < eps:
                raise ValueError("Матрица вырождена или близка к вырожденной")
            # 2. При необходимости меняем строки
            if pivot != k:
                A[k], A[pivot] = A[pivot], A[k]
                b[k], b[pivot] = b[pivot], b[k]
                if verbose:
                    print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                    print_augmented(A, b)

        # 3. Исключаем элементы под диагональю в столбце k
        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} − ({factor:.4f}) · R{k+1}")
                print_augmented(A, b)

    # ── Обратный ход ────────────────────────────────────────
    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i+1} = ({b[i]:.4f} − {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")

    return x

def matrix_diag(A):
    print("\nПроверка диагонального преобладания:")
    for i in range(len(A)):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        print(f"  строка {i+1}: |{A[i,i]:+.1f}| = {diag:.1f}, "
            f"сумма остальных = {off:.1f}, "
            f"{'OK' if diag > off else 'ПЛОХО'}")


print("\nЗадача 1. Система с перестановкой строк и проверкой pivoting\n")

A = [
    [2, 4, -2],
    [1, 3, 1],
    [3, 5, -3]
]
b = [2, 7, 1]

print(f"det A = {np.linalg.det(A)}")

x = gauss_solve(A, b, diag = True)
print("\nРешение:", [round(v, 6) for v in x])


x_np = np.linalg.solve(np.array(A, dtype=float), np.array(b, dtype=float))
print("NumPy:   ", x_np)
print("Совпадает:", np.allclose(x, x_np))


print("\nЗадача 2. Диагональное преобладание и его потеря\n")

A1 =  np.array([
    [10, 2, 1],
    [1, 8, 2],
    [2, 1, 12]
], dtype=float)
A2 = np.array([
    [1, 2, 10],
    [2, 8, 1],
    [12, 1, 2]
], dtype=float)
b1 = np.array([13, 11, 15], dtype=float)

print(f"det A1 = {np.linalg.det(A1)}")
print(f"det A2 = {np.linalg.det(A2)}")
print(f"cond A1 = {np.linalg.cond(A1)}")
print(f"cond A2 = {np.linalg.cond(A2)}")

matrix_diag(A1)
matrix_diag(A2)

x = gauss_solve(A2, b1, diag = True)
print("\nРешение:", [round(v, 6) for v in x])

x_np = np.linalg.solve(np.array(A2, dtype=float), np.array(b1, dtype=float))
print("NumPy:   ", x_np)
print("Совпадает:", np.allclose(x, x_np))