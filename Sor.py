import numpy as np

# -----------------------------
# MATRIZ DEL PROBLEMA
# -----------------------------

A = np.array([
[62,24,1,8,15],
[23,50,7,14,16],
[4,6,58,20,22],
[10,12,19,66,3],
[11,18,25,2,54]
],dtype=float)

b = np.array([110,110,110,110,110],dtype=float)

x0 = np.zeros(len(A))

tol = 1e-6


# -----------------------------
# ECUACIONES DESPEJADAS
# -----------------------------
def mostrar_ecuaciones(A,b):

    n=len(A)

    print("\nEcuaciones despejadas:\n")

    for i in range(n):

        ecuacion=f"x{i+1} = ( {b[i]} "

        for j in range(n):
            if j!=i:
                ecuacion+=f"- ({A[i][j]})x{j+1} "

        ecuacion+=f") / {A[i][i]}"

        print(ecuacion)


# -----------------------------
# DIAGONAL DOMINANTE
# -----------------------------
def diagonal_dominante(A):

    n=len(A)
    dominante=True

    for i in range(n):

        suma=sum(abs(A[i][j]) for j in range(n) if j!=i)

        if abs(A[i][i]) < suma:
            dominante=False

    if dominante:
        print("\nLa matriz ES diagonal dominante")
    else:
        print("\nLa matriz NO es diagonal dominante")


# -----------------------------
# DEFINIDA POSITIVA
# -----------------------------
def definida_positiva(A):

    valores=np.linalg.eigvals(A)

    print("\nAutovalores de A:")
    print(valores)

    if np.all(valores>0):
        print("\nLa matriz es definida positiva")
        return True
    else:
        print("\nLa matriz NO es definida positiva")
        return False


# -----------------------------
# MATRIZ TJ (JACOBI)
# -----------------------------
def matriz_Tj(A):

    D=np.diag(np.diag(A))
    L_U=A-D

    Tj=-np.linalg.inv(D)@L_U

    print("\nMatriz Tj:\n",Tj)

    return Tj


# -----------------------------
# RADIO ESPECTRAL
# -----------------------------
def calcular_lambda(Tj):

    valores=np.linalg.eigvals(Tj)

    print("\nAutovalores de Tj:")
    print(valores)

    lam=max(abs(valores))

    print("\nρ(Tj) =",lam)

    return lam


# -----------------------------
# OMEGA OPTIMO
# -----------------------------
def calcular_omega(lam):

    omega=2/(1+np.sqrt(1-lam**2))

    print("\nOmega óptimo =",omega)

    return omega


# -----------------------------
# JACOBI
# -----------------------------
def jacobi(A,b,x0,tol):

    n=len(A)
    x=x0.copy()
    k=0

    while True:

        x_new=np.zeros(n)

        for i in range(n):

            suma=sum(A[i][j]*x[j] for j in range(n) if j!=i)

            x_new[i]=(b[i]-suma)/A[i][i]

        if np.linalg.norm(x_new-x) <= tol:
            break

        x=x_new
        k+=1

    return x_new,k


# -----------------------------
# GAUSS SEIDEL
# -----------------------------
def gauss_seidel(A,b,x0,tol):

    n=len(A)
    x=x0.copy()
    k=0

    while True:

        x_old=x.copy()

        for i in range(n):

            suma1=sum(A[i][j]*x[j] for j in range(i))
            suma2=sum(A[i][j]*x_old[j] for j in range(i+1,n))

            x[i]=(b[i]-suma1-suma2)/A[i][i]

        if np.linalg.norm(x-x_old)<=tol:
            break

        k+=1

    return x,k


# -----------------------------
# SOR
# -----------------------------
def SOR(A,b,x0,omega,tol):

    n=len(A)
    x=x0.copy()
    k=0

    while True:

        x_old=x.copy()

        for i in range(n):

            suma1=sum(A[i][j]*x[j] for j in range(i))
            suma2=sum(A[i][j]*x_old[j] for j in range(i+1,n))

            x[i]=(1-omega)*x_old[i] + (omega/A[i][i])*(b[i]-suma1-suma2)

        if np.linalg.norm(x-x_old)<=tol:
            break

        k+=1

    return x,k


# -----------------------------
# PROGRAMA PRINCIPAL
# -----------------------------

print("Matriz A:\n",A)
print("\nVector b:\n",b)

mostrar_ecuaciones(A,b)

diagonal_dominante(A)

if definida_positiva(A):

    Tj=matriz_Tj(A)

    lam=calcular_lambda(Tj)

    omega=calcular_omega(lam)

    # Jacobi
    sol_j,it_j=jacobi(A,b,x0,tol)

    # Gauss Seidel
    sol_gs,it_gs=gauss_seidel(A,b,x0,tol)

    # SOR
    sol_sor,it_sor=SOR(A,b,x0,omega,tol)

    print("\n----------------------")
    print("RESULTADOS")
    print("----------------------")

    print("\nJacobi:")
    print("Iteraciones:",it_j)
    print("Solución:",sol_j)

    print("\nGauss Seidel:")
    print("Iteraciones:",it_gs)
    print("Solución:",sol_gs)

    print("\nSOR:")
    print("Iteraciones:",it_sor)
    print("Solución:",sol_sor)