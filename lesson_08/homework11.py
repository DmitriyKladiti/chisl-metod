import numpy as np
import matplotlib.pyplot as plt


def build_matrix(n):
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)

    A = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        A[k, k] = 2.0 * inv_h2
        if k > 0:
            A[k, k - 1] = -inv_h2
        if k < n - 1:
            A[k, k + 1] = -inv_h2

    b = np.ones(n, dtype=np.float64)
    return A, b

def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    """
    Метод Якоби для решения Ax = b.
    
    Возвращает: (x, journal, status)
      x       — найденное приближение
      journal — список записей {iter, residual, step}
      status  — 'ok' | 'max_iter' | 'diverged'
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)
    
    diag = np.diag(A)
    if np.any(np.abs(diag) < 1e-15):
        raise ValueError("На диагонали есть нули — метод Якоби неприменим")
    
    journal = []
    prev_residual = None
    
    for k in range(1, max_iter + 1):
        # ── Итерация Якоби ──────────────────────────────────
        x_new = (b - A @ x + diag * x) / diag
        
        # ── Контрольные величины ────────────────────────────
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        
        journal.append({
            "iter": k,
            "residual": residual,
            "step": step,
        })
        
        if verbose:
            print(f"iter {k:3d}: residual = {residual:.3e}, "
                  f"step = {step:.3e}")
        
        # ── Проверка расходимости ───────────────────────────
        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual
        
        # ── Условия остановки ───────────────────────────────
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        
        x = x_new
    
    return x, journal, "max_iter"

def plot_convergence(journal, x_exact=None, A=None, b=None):
    """Строит графики невязки и шага по итерациям."""
    iters = [r["iter"] for r in journal]
    residuals = [r["residual"] for r in journal]
    steps = [r["step"] for r in journal]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    axes[0].semilogy(iters, residuals, 'o-', color='steelblue', lw=2)
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel(r"$\|Ax^{(k)} - b\|$")
    axes[0].set_title("Невязка")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].semilogy(iters, steps, 's-', color='crimson', lw=2)
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|$")
    axes[1].set_title("Шаг")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def check_dig(A):
    print("\nПроверка диагонального преобладания:")
    for i in range(len(A)):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        print(f"  строка {i+1}: |{A[i,i]:+.1f}| = {diag:.1f}, "
            f"сумма остальных = {off:.1f}, "
            f"{'OK' if diag >= off else 'ПЛОХО'}")


print("\nЗадача 1. Уравнение Пуассона на сетке (модель теплопроводности)\n")

A, b = build_matrix(20)
# print(A)
check_dig(A)

x, journal, status = jacobi(A, b, eps=1e-8, max_iter=10000)
print(f"\nСтатус: {status}")
print(f"Итераций: {len(journal)}")
print(f"Решение:  {np.round(x, 10)}")

n = 20
h = 1.0 / (n + 1)
x1 = np.arange(1, n + 1) * h
u_exact = x1 * (1.0 - x1) / 2.0

max_err_exact = np.max(np.abs(x - u_exact))
x_np = np.linalg.solve(A, b)
max_err_np = np.max(np.abs(x - x_np))

print(f"Макс. ошибка к точному u(x): {max_err_exact:.3e}")
print(f"Макс. расхождение с np.linalg.solve: {max_err_np:.3e}")
print(f"Совпадает с np.linalg.solve: {np.allclose(x, x_np, atol=1e-8)}")

# plot_convergence(journal)

print("Для n = 50")
A, b = build_matrix(50)
x, journal, status = jacobi(A, b, eps=1e-8, max_iter=10000)
print(f"Статус: {status}")
print(f"Итераций: {len(journal)}")
print(f"Решение:  {np.round(x, 10)}")


print("\nЗадача 2. Влияние начального приближения и перестановки строк\n")

A = np.array(
    [
        [1.0, 2.0, -3.0, 1.0],
        [4.0, -1.0, 1.0, 2.0],
        [2.0, 3.0, 1.0, -1.0],
        [1.0, -2.0, 3.0, 5.0],
    ],
    dtype=np.float64,
)
b = np.array([5.0, 0.0, 10.0, 3.0], dtype=np.float64)

check_dig(A)

# x0 = np.zeros_like(b, dtype=np.float64)
x, journal, status = jacobi(A, b, eps=1e-10, max_iter=500)
print(f"Статус: {status}")
print(f"Итераций: {len(journal)}")
print(f"Решение:  {np.round(x, 10)}")

# plot_convergence(journal)

A = np.array(
    [
        [4.0, -1.0, 1.0, 2.0],
        [1.0, 2.0, -3.0, 1.0],
        [1.0, -2.0, 3.0, 5.0],
        [2.0, 3.0, 1.0, -1.0],        
    ],
    dtype=np.float64,
)
b = np.array([0.0, 5.0, 3.0, 10.0], dtype=np.float64)

check_dig(A)
x, journal, status = jacobi(A, b, eps=1e-10, max_iter=500)
print(f"Статус: {status}")
print(f"Итераций: {len(journal)}")
print(f"Решение:  {np.round(x, 10)}")