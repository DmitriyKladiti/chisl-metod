import math, mpmath

def experiment(f_bad, f_good, xs, f_exact):
    print(f"{'x':>10} | {'bad':>14} | {'good':>14} | "
          f"{'err_bad':>10} | {'err_good':>10}")
    print("-" * 78)
    for x in xs:
        b  = f_bad(x)
        g  = f_good(x)
        ex = f_exact(x)                    # независимый эталон
        eb = abs(b - ex) / abs(ex) if ex else float('inf')
        eg = abs(g - ex) / abs(ex) if ex else float('inf')
        print(f"{x:>10.0e} | {b:>14.8e} | {g:>14.8e} | "
              f"{eb:>10.2e} | {eg:>10.2e}")

def relative_error(approx, exact):
    return abs(approx - exact) / abs(exact)

print(relative_error(math.pi, 3.14))
print(relative_error(0.3, (0.1 + 0.2)))

total = 0.0
for _ in range(10_000_000):
    total += 0.1
vals = [0.1] * 10_000_000

print(relative_error((math.fsum(vals)), total))

# Пример: f(x) = (1 - cos x) / x^2
xs = [10**10, 10**12, 10**14]
experiment(
    f_bad  = lambda x: (math.sqrt(x-1) - math.sqrt(x)) ,
    f_good = lambda x: 2 * (math.sqrt(x-1) - math.sqrt(x)),
    xs     = xs,
    f_exact= lambda x: float(mpmath.limit(lambda t: (math.sqrt(x-1) - math.sqrt(x)), x))
)