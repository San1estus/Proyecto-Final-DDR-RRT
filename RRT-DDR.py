import argparse
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle

from ompl import base as ob
from ompl import geometric as og
from ompl import control as oc
from ompl import util as ou
import time
# Circulos = (cx, cy, radio)
# Rectangulos = (x,y, ancho, alto)
ou.setLogLevel(ou.LOG_WARN)
CIRCLES = [(0.0, 0.0, 1.2)] 
RECTS = [(3.0, -8.0, 1.5, 14.0)]
# Limites del mundo
WORLD = [-10, 10, -10, 10]

# Limite de velocidad de las ruedas
V_MAX = 1.0

# Configuraciones inicial y meta
START = [-5, -5, 0.0]
GOAL = [8, 8, 1.0]

# Robot
ROBOT_RADIUS = 1 # El radio para verificar colisiones
WHEEL_LENGTH = 0.7
WHEEL_WIDTH = 0.2
B = 1
    
def distToRect(px, py, rx, ry, w, h):
        dx = max(rx - px, 0.0, px - (rx + w))
        dy = max(ry - py, 0.0, py - (ry + h))
        if dx == 0.0 and dy == 0.0:
            return -1.0
        return math.hypot(dx, dy)



def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def makePropagator(integrador):
    def propagate(state, control, duration, result):
        s = np.array([state.getX(), state.getY(), state.getYaw()])
        s_new = integrador(s, control[0], control[1], duration)
        result.setX(s_new[0]); result.setY(s_new[1]); result.setYaw(wrap(s_new[2]))
    return propagate
# modelo: derivadas del estado (x, y, theta) para controles (v, w)
def f(s, wr, wl):
    theta = s[2]    
    v = (wr+wl)/2
    w = (wr-wl)/(2*B)
    return np.array([v*math.cos(theta), v*math.sin(theta), w])


class Robot:
    def __init__(self, x, y, theta, B, radius):
        self.x = x
        self.y = y
        self.theta = theta
        self.B = B
        self.radius = radius
    def dynamics(self, state, control):
        _, _, theta = state
        wr, wl = control
        v = (wr + wl) / 2
        w = (wr - wl) / (2 * self.B)
        dx = v * math.cos(theta)
        dy = v * math.sin(theta)
        dtheta = w
        return np.array([dx, dy, dtheta])
    def integrate(self, state, control, dt, method='rk4'):
        if method == 'euler':
            return self.euler(state, control, dt)
        elif method == 'rk4':
            return self.rk4(state, control, dt)
        else:
            raise ValueError("Método de integración no soportado: {}".format(method))
    def euler(self, state, control, dt):
        return state + dt * self.dynamics(state, control)

    def rk4(self, state, control, dt):
        k1 = self.dynamics(state, control)
        k2 = self.dynamics(state+dt/2 * k1, control)
        k3 = self.dynamics(state+dt/2 * k2, control)
        k4 = self.dynamics(state+dt * k3, control)
        return state + dt/6*(k1+2*k2+2*k3+k4)
    
    def wheelVertices(self, side):
        cx = side * self.B
        cy = 0

        local = np.array([
            [cx - WHEEL_WIDTH/2, cy - WHEEL_LENGTH/2],
            [cx + WHEEL_WIDTH/2, cy - WHEEL_LENGTH/2],
            [cx + WHEEL_WIDTH/2, cy + WHEEL_LENGTH/2],
            [cx - WHEEL_WIDTH/2, cy + WHEEL_LENGTH/2]
        ])

        R = np.array([
            [math.cos(self.theta + math.pi/2), -math.sin(self.theta + math.pi/2)],
            [math.sin(self.theta + math.pi/2),  math.cos(self.theta + math.pi/2)]
        ])
        # Se suma pi/2 para que las ruedas estén alineadas con la dirección del robot

        # Transformación a coordenadas globales
        return local @ R.T + np.array([self.x, self.y])

    def draw(self, ax):
        self.body = Circle((self.x, self.y), self.radius, color="tab:blue", alpha=0.7)
        ax.add_patch(self.body)
        self.direction, = ax.plot([self.x, self.x + self.radius * math.cos(self.theta)],
                                  [self.y, self.y + self.radius * math.sin(self.theta)], color="tab:red", linewidth=2)
        self.left_wheel = Polygon(self.wheelVertices(-1), closed=True, color="tab:gray")
        self.right_wheel = Polygon(self.wheelVertices(1), closed=True, color="tab:gray")
        ax.add_patch(self.left_wheel)
        ax.add_patch(self.right_wheel)

    def update(self, state):
        self.x, self.y, self.theta = state
        self.body.center = (self.x, self.y)
        self.direction.set_data([self.x, self.x+self.radius * math.cos(self.theta)],
                                [self.y, self.y+self.radius * math.sin(self.theta)])
        self.left_wheel.set_xy(self.wheelVertices(-1))
        self.right_wheel.set_xy(self.wheelVertices(1))
        
class Environment:
    def __init__(self, world, circles, rectangles):
        self.world = world
        self.circles = circles
        self.rectangles = rectangles
    
    def isPointValid(self, x, y, robot_radius):
        d = min(x - self.world[0], self.world[1] - x, y - self.world[2], self.world[3] - y)
        for cx, cy, r in self.circles:
            d = min(d, math.hypot(x - cx, y - cy) - r)
        for px, py, w, h in self.rectangles:
            d = min(d, distToRect(x, y, px, py, w, h))
        return d >= robot_radius

    def isStateValid(self, state, robot_radius):
        x, y = state.getX(), state.getY()
        return self.isPointValid(x, y, robot_radius)

    def draw(self, ax):
        for cx, cy, r in self.circles:
            ax.add_patch(Circle((cx,cy), r, color = "green"))
        for rx, ry, w, h in self.rectangles:
            ax.add_patch(Rectangle((rx, ry), w, h, color = "gray"))
            
def exacta(s, wr, wl, t):
    # solución analítica para v y w constantes (w != 0): un arco de círculo
    x, y, th = s
    v = (wr+wl)/2
    w = (wr-wl)/(2*B)
    if abs(w) < 1e-9:
        return (x+v*t*math.cos(th), y + v*t*math.sin(th), th)
    return (x + v/w * (math.sin(th + w*t) - math.sin(th)), y - v/w * (math.cos(th + w*t) - math.cos(th)), th + w*t)

# def planDDR(integrador = euler, paso = 0.05):
#     space = ob.SE2StateSpace()
#     bounds = ob.RealVectorBounds(2)
#     bounds.setLow(-10)
#     bounds.setHigh(10)
#     space.setBounds(bounds)

#     cSpace = oc.RealVectorControlSpace(space, 2)
#     cb = ob.RealVectorBounds(2)
#     cb.setLow(-V_MAX); cb.setHigh(V_MAX)
#     cSpace.setBounds(cb)

#     ss = oc.SimpleSetup(cSpace)
#     ss.setStateValidityChecker(isStateValid)
#     ss.setStatePropagator(makePropagator(integrador))

#     si =  ss.getSpaceInformation()
#     si.setPropagationStepSize(paso)
#     si.setMinMaxControlDuration(1, 10)
    
#     start = ss.getStateSpace().allocState()
#     start.setX(START[0]); start.setY(START[1]); start.setYaw(START[2])
 
#     goal = ss.getStateSpace().allocState()
#     goal.setX(GOAL[0]); goal.setY(GOAL[1]); goal.setYaw(GOAL[2])

#     ss.setStartAndGoalStates(start, goal, 0.3)

#     ss.setPlanner(oc.RRT(si))
#     solved = ss.solve(5.0)
#     if not ss.haveExactSolutionPath():
#         return None
#     path = ss.getSolutionPath()
#     #path.interpolate()
#     controles = [(path.getControl(i)[0], path.getControl(i)[1], path.getControlDurations()[i]) for i in range(path.getControlCount())]
#     states = [(s.getX(), s.getY(), s.getYaw()) for s in path.getStates()]
#     ##print(ss.haveExactSolutionPath())
#     return states, controles


def replayExacto(controles, s0, paso):
    s = np.array(s0, dtype=float)
    choques = 0

    for vr, vl, duracion in controles:
        T = duracion

        for t in np.linspace(0, T, 21)[1:]:
            p = exacta(s, vr, vl, t)

            if not isPointValid(p[0], p[1]):
                choques += 1

        s = np.array(exacta(s, vr, vl, T))

    return s, choques

def plot(states):
    fig, ax = plt.subplots(figsize=(7,7))
    ax.set_xlim(-10,10); ax.set_ylim(-10,10)
    ax.set_aspect('equal')
    for cx, cy, r in CIRCLES:
        ax.add_patch(Circle((cx,cy), r))
    xs = [s[0] for s in states]
    ys = [s[1] for s in states]
    ax.plot(xs, ys)
    ax.plot(xs[0],ys[0],"go")
    ax.plot(xs[-1],ys[-1],"r*")
    plt.show()

def animate(states):
    fig, ax = plt.subplots(figsize=(7,7))
    ax.set_xlim(-10,10); ax.set_ylim(-10,10)
    ax.set_aspect('equal')
    for cx, cy, r in CIRCLES:
        ax.add_patch(Circle((cx,cy), r))
    for rx, ry, w, h in RECTS:
        ax.add_patch(Rectangle((rx, ry), w, h, color = "gray"))
    xs = [s[0] for s in states]
    ys = [s[1] for s in states]

    ax.plot(xs[0],ys[0],"go")
    ax.plot(xs[-1],ys[-1],"r*")

    robot = Circle((xs[0], ys[0]), ROBOT_RADIUS, color = "tab:blue")
    ax.add_patch(robot)
    trail, = ax.plot([], [], '-', color = "tab:green")
    def update(k):
        robot.center = (xs[k], ys[k])
        trail.set_data(xs[:k+1],ys[:k+1])

        return robot, trail

    anim = FuncAnimation(fig, update, frames = len(states), interval = 50)
    anim.save("simulacion1.gif", writer = "pillow", fps=20)
    plt.show()

def experimento():
    s0 = np.array([0.0, 0.0, 0.0])
    wr, wl, T = 1, 0.2, 10
    ref = exacta(s0, wr, wl, T)
    #print("dt      err_euler   err_rk4")
    dts, errs_e, errs_r = [], [], []
    for dt in [0.5, 0.2, 0.1, 0.05]:
        se = s0.copy()      # estado integrado con Euler
        sr = s0.copy()      # estado integrado con RK4
        for _ in range(round(T / dt)):
            se = euler(se, wr, wl, dt)
            sr = rk4(sr, wr, wl, dt)
        err_e = math.hypot(se[0] - ref[0], se[1] - ref[1])
        err_r = math.hypot(sr[0] - ref[0], sr[1] - ref[1])
        dts.append(dt)

        errs_e.append(err_e)
        errs_r.append(err_r)
    plt.loglog(dts, errs_e, "o-", label="Euler")
    plt.loglog(dts, errs_r, "s-", label="RK4")
    plt.xlabel("dt (s)")
    plt.ylabel("Error de posición final")
    plt.grid(True, which="both")
    plt.legend()
    plt.savefig("integradores.png", dpi=200)
    plt.show()
    for i in range(len(dts)-1):
        print("EULER", math.log(errs_e[i]/errs_e[i+1])/math.log(dts[i]/dts[i+1]))
    for i in range(len(dts)-1):
        print("RUNGE-KUTTA",math.log(errs_r[i]/errs_r[i+1])/math.log(dts[i]/dts[i+1]))

# def experimentoOMPL(paso=0.05, N=10):
#     for nombre, integ in (("Euler", euler), ("RK4", rk4)):
#         errs, chs, tiempos, llega = [], [], [], []
#         for _ in range(N):
#             t0 = time.time()
#             out = planDDR(integ, paso)
#             tc = time.time() - t0
#             if out is None:
#                 continue
#             states, controles = out
#             s_real, choques = replayExacto(controles, START, paso)
#             err = math.hypot(s_real[0]-states[-1][0], s_real[1]-states[-1][1])
#             errs.append(err); chs.append(choques); tiempos.append(tc)
#             llega.append(math.hypot(s_real[0] - GOAL[0], s_real[1] - GOAL[1]) < 0.3)
#         success = sum(llega)
#         error_medio = np.mean(errs) if errs else float('nan')
#         con_choques = sum(c > 0 for c in chs)
#         tiempo_medio = np.mean(tiempos) if tiempos else float('nan')
#         print("Intentos:", N,"\nIntegrador:", nombre, "\nLlego a la meta:", success, "\nPlanes con solucion:",len(errs), "\nMedia de error:", error_medio)
#         print("Ejecuciones con choques:", con_choques, "\nTiempo promedio:", tiempo_medio, "\n")

# states, _ = planDDR()
# animate(states)
# experimentoOMPL()
def simulate(robot: Robot, environment: Environment, controls, dt, method='rk4'):
    state = [robot.x, robot.y, robot.theta]
    states = [state.copy()]
    for control in controls:
        for _ in range(round(1/dt)):
            state = robot.integrate(state, control, dt, method)
            states.append(state.copy())
    return states
        
def animate(robot: Robot, states, ax, interval=50):
    trajectory, = ax.plot([], [], '-', color="tab:orange")
    def update(frame):
        robot.update(states[frame])
        x = [state[0] for state in states[:frame]]
        y = [state[1] for state in states[:frame]]
        trajectory.set_data(x, y)
        return robot.body, robot.direction, robot.left_wheel, robot.right_wheel, trajectory

    return FuncAnimation(ax.figure, update, frames = len(states), interval = interval)

def selectStates(event, ax, start_marker, goal_marker):
    if event.inaxes != ax:
        return

    # Estado inicial
    if event.button == 1 and selected_states["selecting_start_angle"]:
        angle = math.atan2(event.ydata - selected_states["start"][1], event.xdata - selected_states["start"][0])
        selected_states["start"] = (selected_states["start"][0], selected_states["start"][1], angle)
        updateDirection(start_direction, selected_states["start"])
        selected_states["selecting_start_angle"] = not selected_states["selecting_start_angle"]

    elif event.button == 1 and not selected_states["selecting_start_angle"]:
        selected_states["start"] = (event.xdata, event.ydata, 0.0)
        start_marker.set_data([event.xdata], [event.ydata])
        selected_states["selecting_start_angle"] = not selected_states["selecting_start_angle"]
    # Estado meta
    elif event.button == 3 and selected_states["selecting_goal_angle"]:
        angle = math.atan2(event.ydata - selected_states["goal"][1], event.xdata - selected_states["goal"][0])
        selected_states["goal"] = (selected_states["goal"][0], selected_states["goal"][1], angle)
        updateDirection(goal_direction, selected_states["goal"])
        selected_states["selecting_goal_angle"] = not selected_states["selecting_goal_angle"]

    elif event.button == 3 and not selected_states["selecting_goal_angle"]:
        selected_states["goal"] = (event.xdata, event.ydata, 0.0)
        goal_marker.set_data([event.xdata], [event.ydata])
        selected_states["selecting_goal_angle"] = not selected_states["selecting_goal_angle"]
    print("Configuración inicial:", selected_states["start"])
    print("Configuración objetivo:", selected_states["goal"])

    ax.figure.canvas.draw_idle()

controls = [
    (1.0, 1.0),
    (1.0, 0.2),
    (0.2, 1.0),
    (1.0, 1.0)
]
fig, ax = plt.subplots()
start_marker, = ax.plot([], [], "go", markersize=10, label="Estado inicial")
goal_marker, = ax.plot([], [], "ro", markersize=10, label="Estado objetivo")
start_direction, = ax.plot([], [], color="green", linewidth=2)
goal_direction, = ax.plot([], [], color="red", linewidth=2)

def updateDirection(line, state, length=1.0):
    x, y, theta = state

    line.set_data([x, x + length * math.cos(theta)], [y, y + length * math.sin(theta)])

selected_states = {
    "start": None,
    "goal": None,
    "selecting_start_angle": False,
    "selecting_goal_angle": False
}

fig.canvas.mpl_connect('button_press_event', lambda event: selectStates(event, ax, start_marker, goal_marker))
robot = Robot(-5, -5, 0, B=B+0.1, radius=1)
environment = Environment(WORLD, CIRCLES, RECTS) 

environment.draw(ax)
robot.draw(ax)

ax.set_xlim(environment.world[0], environment.world[1])
ax.set_ylim(environment.world[2], environment.world[3])
ax.set_aspect("equal")


states = simulate(robot, environment, controls, 0.05)
anim = animate(robot, states, ax)
plt.show()
print("Configuración inicial:", selected_states["start"])
print("Configuración objetivo:", selected_states["goal"])
# print("Estados generados:", len(states))
# print("Estado inicial:", states[0])
# print("Estado final:", states[-1])