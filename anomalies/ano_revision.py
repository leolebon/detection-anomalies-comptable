# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 10:05:13 2026

@author: leole
"""

# %% moindres carrés linéaires
import numpy as np
import scipy.linalg as nla
import matplotlib.pyplot as plt

Tx = np.array([3.5, 5, 7])
Ty = np.array([7, 9, 14])

A = np.array([[x**2, x, 1] for x in Tx])
b = Ty

Q1, R1 = nla.qr(A, mode="economic")

QTb = np.dot(np.transpose(Q1), b)
alpha, beta, gam = nla.solve_triangular(R1, QTb, lower=False)


def f(x):
    return alpha * x**2 + beta * x + gam


plt.scatter(Tx, Ty)
xplot = np.linspace(2, 8, 100)
yplot = np.array([f(x) for x in xplot])
plt.plot(xplot, yplot)
plt.show()

# %% Méthode Newton racine (1 variable)


def f(x):
    return 3 * x**2 - 3


def fp(x):
    return 6 * x


u = 4

for i in range(0, 6):
    print(u, "\n")
    u = u - f(u) / fp(u)
# racine simple => convergence quadratique (nb décimales correctes double par itération)

u = 8


def f(x):
    return (4 - x) ** 2


def fp(x):
    return -2 * (4 - x)


for i in range(0, 16):
    print(u, "\n")
    u = u - f(u) / fp(u)

# racine double => convergence linéaire (nb décimales correctes toutes les 3 ou 4 itérations)
# %% Méthode Newton minima locaux (1 variable)

alpha, beta, gam, mu = (
    1.5870106105525719,
    -3.1447447637103476,
    -0.37473299354311346,
    7.484053576868045,
)


def f(x):
    return alpha * x**3 + beta * x**2 + gam * x + mu


def fp(x):
    return 3 * alpha * x**2 + 2 * beta * x + gam


def fsec(x):
    return 6 * alpha * x + 2 * beta


u = 0.8

for i in range(0, 16):
    print(u, "\n")
    u = u - fp(u) / fsec(u)

xplot = np.linspace(-1, 3, 100)
yplot = np.array([f(x) for x in xplot])
ypplot = np.array([fp(x) for x in xplot])

plt.scatter(u, f(u))
plt.plot(xplot, yplot)
plt.plot(xplot, ypplot)

# %%

def f1(X):
    x,y = X
    return x**2 + y**2 - 4

def f2(X):
    x,y = X
    return y - x**2

def F(X):
    return np.array([f1(X),f2(X)])

def J(X):
    x,y = X
    return np.array([[2*x, 2*y],[-2*x,1]])

X = np.array([1,1])

for i in range(0,8):
    Fv = F(X)
    Jv = J(X)
    delta = nla.solve(Jv,-Fv)
    
    X = X + delta
    print(X, "\n")
    
#plot

x = np.linspace(-2, 2, 200)

# 2. Tracé des deux courbes
plt.plot(x, x**2, label="Parabole : y = x²", color="green")
plt.plot(x, np.sqrt(4 - x**2), label="Cercle (partie haute)", color="blue")

# 3. Affichage du point d'intersection trouvé par Newton
x_sol, y_sol = X
plt.scatter(x_sol, y_sol, color="red", s=100, label="Point trouvé (Newton)")

# 4. Mise en page
plt.legend()
plt.grid(True)
plt.show()