import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid, simpson

# Parámetros de la flor
a = 5
k = 6

# Theta y radio
theta = np.linspace(0, 2 * np.pi, 1000)
r = a * np.cos(k * theta)

# Coordenadas polares a cartesianas
vx = r * np.cos(theta)
vy = r * np.sin(theta)

# Integración acumulativa
x = cumulative_trapezoid(vx, theta, initial=0)
y = cumulative_trapezoid(vy, theta, initial=0)

# Área usando fórmula polar
area = 0.5 * simpson(r**2, theta)

# Dibujar por secciones con cambio de color
plt.figure(figsize=(6, 6))

# Definir secciones
n_secciones = 2 * k  # 12 para k=6
puntos_por_seccion = len(x) // n_secciones

# Alternar colores
colores = ['yellow', 'orange']

for i in range(n_secciones):
    inicio = i * puntos_por_seccion
    fin = (i + 1) * puntos_por_seccion
    plt.fill(x[inicio:fin], y[inicio:fin], color=colores[i % 2], alpha=0.6)

# Contorno azul
plt.plot(x, y, color='blue')

# Decoración
plt.title("Flor rellena trazada por integrales")
plt.axis('equal')
plt.grid(True)
plt.xlabel("x(t)")
plt.ylabel("y(t)")
plt.legend([f"Área ≈ {area:.2f}"], loc='upper right')
plt.show()