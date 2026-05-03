import numpy as np
import matplotlib.pyplot as plt

def spline_cubico_natural(x, y):
    """
    Calcula los coeficientes del spline cúbico natural
    siguiendo EXACTAMENTE los pasos del algoritmo.
    """
    
    n = len(x) - 1  # número de intervalos
    
    # =========================
    # 1. Calcular h_j
    # =========================
    h = np.zeros(n)
    for j in range(n):
        h[j] = x[j+1] - x[j]
    
    # =========================
    # 2. Definir a_j = y_j
    # =========================
    a = y.copy()
    
    # =========================
    # 3. Construir sistema para c_j
    # =========================
    A = np.zeros((n+1, n+1))
    B = np.zeros(n+1)
    
    # Condiciones naturales
    A[0,0] = 1
    A[n,n] = 1
    
    # Llenar matriz (parte interna)
    for j in range(1, n):
        A[j, j-1] = h[j-1]
        A[j, j]   = 2 * (h[j-1] + h[j])
        A[j, j+1] = h[j]
        
        B[j] = 3 * (
            (a[j+1] - a[j]) / h[j]
            - (a[j] - a[j-1]) / h[j-1]
        )
    
    # =========================
    # 4. Resolver sistema → c_j
    # =========================
    c = np.linalg.solve(A, B)
    
    # =========================
    # 5. Calcular b_j
    # =========================
    b = np.zeros(n)
    for j in range(n):
        b[j] = (
            (a[j+1] - a[j]) / h[j]
            - (h[j]/3) * (2*c[j] + c[j+1])
        )
    
    # =========================
    # 6. Calcular d_j
    # =========================
    d = np.zeros(n)
    for j in range(n):
        d[j] = (c[j+1] - c[j]) / (3*h[j])
    
    # devolvemos coeficientes por intervalo
    return a[:-1], b, c[:-1], d


def evaluar_spline(x, coeffs, xi):
    """
    Evalúa el spline en un punto xi
    """
    a, b, c, d = coeffs
    
    # buscar intervalo
    for j in range(len(x)-1):
        if x[j] <= xi <= x[j+1]:
            dx = xi - x[j]
            return (
                a[j]
                + b[j]*dx
                + c[j]*dx**2
                + d[j]*dx**3
            )
    
    return None


# =========================
# 🔥 EJEMPLO COMPLETO
# =========================

# Datos
x = np.array([0, 1, 2, 3, 4])
y = np.array([1, 2, 0, 2, 3])

# Construir spline
coeffs = spline_cubico_natural(x, y)

# Evaluar
xs = np.linspace(0, 4, 100)
ys = []

for xi in xs:
    ys.append(evaluar_spline(x, coeffs, xi))

# Mostrar coeficientes
a, b, c, d = coeffs
print("Coeficientes:")
print("a =", a)
print("b =", b)
print("c =", c)
print("d =", d)

# =========================
# 📈 Gráfica
# =========================
plt.plot(x, y, 'o', label="Datos")
plt.plot(xs, ys, label="Spline cúbico")
plt.legend()
plt.grid()
plt.title("Spline Cúbico Natural")
plt.show()