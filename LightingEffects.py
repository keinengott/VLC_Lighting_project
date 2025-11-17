#!/usr/bin/env python3
"""
Least-squares polynomial fit WITHOUT NumPy.

Steps:
1. Load (x, y) data from hwdata.csv.
2. For degrees 1, 2, 3, 4:
   - build the normal equations by hand:
        B c = F, where
        B_ij = sum_k x_k^i x_k^j,
        F_i  = sum_k x_k^i y_k,
   - solve Bc = F with Gaussian elimination.
3. Print coefficients and residual norms.
4. Plot data and the chosen cubic fit.
"""

import csv
import math
import matplotlib.pyplot as plt


# ---------- 1. Load data (no NumPy) ----------

filename = "hwdata.csv"

xs = []
ys = []
with open(filename, newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 2:
            continue
        xs.append(float(row[0]))
        ys.append(float(row[1]))

m = len(xs)
print(f"Loaded {m} data points from {filename}")


# ---------- 2. Gaussian elimination solver (no NumPy) ----------

def gauss_solve(A, b):
    """
    Solve A x = b for x using Gaussian elimination with partial pivoting.
    A is an n x n list of lists, b is list of length n.
    """
    n = len(A)
    # Build augmented matrix [A | b]
    M = [A[i][:] + [b[i]] for i in range(n)]

    # Forward elimination
    for k in range(n):
        # Pivot: find row with largest |M[row][k]|
        pivot_row = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[pivot_row][k]) < 1e-14:
            raise ValueError("Matrix is singular or nearly singular")

        # Swap rows
        if pivot_row != k:
            M[k], M[pivot_row] = M[pivot_row], M[k]

        # Eliminate entries below pivot
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            for j in range(k, n + 1):
                M[i][j] -= factor * M[k][j]

    # Back substitution
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += M[i][j] * x[j]
        x[i] = (M[i][n] - s) / M[i][i]

    return x


# ---------- 3. Least-squares polynomial fit by hand ----------

def ls_fit_poly_manual(xs, ys, degree):
    """
    Fit polynomial of given degree using least squares, manually.

    We use the basis {1, x, x^2, ..., x^degree}:
        p(x) = c0 + c1 x + ... + c_d x^d.

    Normal equations:
        B_ij = sum_k x_k^i x_k^j
        F_i  = sum_k x_k^i y_k
        B c = F
    """
    n = degree + 1                           # number of coefficients
    B = [[0.0 for _ in range(n)] for _ in range(n)]
    F = [0.0 for _ in range(n)]

    for k in range(len(xs)):
        xk = xs[k]
        yk = ys[k]
        # row[i] = xk^i for i=0..degree
        row = [1.0]  # x^0
        for i in range(1, n):
            row.append(row[-1] * xk)  # x^i = x^(i-1) * x

        # Update B and F
        for i in range(n):
            F[i] += row[i] * yk
            for j in range(n):
                B[i][j] += row[i] * row[j]

    # Solve B c = F
    coeffs = gauss_solve(B, F)
    return coeffs


def eval_poly(coeffs, x):
    """
    Evaluate polynomial with given coeffs at scalar x:

        p(x) = c0 + c1 x + c2 x^2 + ...
    """
    value = 0.0
    power = 1.0  # x^0
    for c in coeffs:
        value += c * power
        power *= x
    return value


def residual_norm(xs, ys, coeffs):
    """
    Compute ||y - p(x)||_2 manually.
    """
    s = 0.0
    for x, y in zip(xs, ys):
        r = y - eval_poly(coeffs, x)
        s += r * r
    return math.sqrt(s)


# ---------- 4. Fit degrees 1,2,3,4 and inspect errors ----------

degrees = [2, 3, 4, 5, 6, 7, 8]
fits = {}
errors = {}

for d in degrees:
    coeffs = ls_fit_poly_manual(xs, ys, d)
    fits[d] = coeffs
    err = residual_norm(xs, ys, coeffs)
    errors[d] = err

    print(f"\nDegree {d} fit:")
    for j, cj in enumerate(coeffs):
        print(f"  c{j} = {cj:.6f}")
    print(f"  ||residual||_2 = {err:.6f}")

# Choose degree with smallest residual norm (info)
best_degree = min(degrees, key=lambda d: errors[d])
print(f"\nBest degree by residual norm on training data: {best_degree}")

# For our model, we pick the cubic as a good compromise.
cubic_coeffs = fits[3]
print("\nChosen model: cubic polynomial")
for j, cj in enumerate(cubic_coeffs):
    print(f"  c{j} = {cj:.6f}")


# ---------- 5. Plot data and cubic fit ----------

# Create a fine grid of x values on [-1, 1]
N_plot = 400
x_plot = [-1.0 + 2.0 * i / (N_plot - 1) for i in range(N_plot)]
y_plot = [eval_poly(cubic_coeffs, xp) for xp in x_plot]

plt.figure(figsize=(8, 5))
plt.scatter(xs, ys, label="data", marker="x")
plt.plot(x_plot, y_plot, label="Least-squares cubic fit", linewidth=2)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Least-squares recovery of underlying function")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
