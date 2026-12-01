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

# Limites de velocidad
V_MIN, V_MAX = -1, 1
W_MAX = 1

# Configuraciones inicial y meta
START = [-5, -5, 0.0]
GOAL = [8, 8, 1.0]

# Robot
ROBOT_RADIUS = 1
    
def distToRect(px, py, rx, ry, w, h):
        dx = max(rx - px, 0.0, px - (rx + w))
        dy = max(ry - py, 0.0, py - (ry + h))
        if dx == 0.0 and dy == 0.0:
            return -1.0
        return math.hypot(dx, dy)


def isPointValid(x, y):
    d = min(x - WORLD[0], WORLD[1] - x, y - WORLD[2], WORLD[3] - y)
    for cx, cy, r in CIRCLES:
        d = min(d, math.hypot(x - cx, y - cy) - r)
    for px, py, w, h in RECTS:
        d = min(d, distToRect(x, y, px, py, w, h))
    return d >= ROBOT_RADIUS

def isStateValid(state):
    x, y = state.getX(), state.getY()
    return isPointValid(x, y)
    

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def makePropagator(integrador):
    def propagate(state, control, duration, result):
        s = np.array([state.getX(), state.getY(), state.getYaw()])
        s_new = integrador(s, control[0], control[1], duration)
        result.setX(s_new[0]); result.setY(s_new[1]); result.setYaw(wrap(s_new[2]))
    return propagate
# modelo: derivadas del estado (x, y, theta) para controles (v, w)
def f(s, v, w):
    theta = s[2]    
    return np.array([v*math.cos(theta), v*math.sin(theta), w])

def euler(s, v, w, dt):
    return s + dt * f(s, v, w)

def rk4(s, v, w, dt):
    k1 = f(s, v, w)
    k2 = f(s+dt/2 * k1, v, w)
    k3 = f(s+dt/2 * k2, v, w)
    k4 = f(s+dt * k3, v, w)
    return s + dt/6*(k1+2*k2+2*k3+k4)

def exacta(s, v, w, t):
    # solución analítica para v y w constantes (w != 0): un arco de círculo
    x, y, th = s
    if abs(w) < 1e-9:
        return (x+v*t*math.cos(th), y + v*t*math.sin(th), th)
    return (x + v/w * (math.sin(th + w*t) - math.sin(th)), y - v/w * (math.cos(th + w*t) - math.cos(th)), th + w*t)

def planDDR(integrador = euler, paso = 0.05):
    space = ob.SE2StateSpace()
    bounds = ob.RealVectorBounds(2)
    bounds.setLow(-10)
    bounds.setHigh(10)
    space.setBounds(bounds)

    cSpace = oc.RealVectorControlSpace(space, 2)
    cb = ob.RealVectorBounds(2)
    cb.setLow(0, V_MIN); cb.setHigh(0, V_MAX)
    cb.setLow(1, -W_MAX); cb.setHigh(1, W_MAX)
    cSpace.setBounds(cb)

    ss = oc.SimpleSetup(cSpace)
    ss.setStateValidityChecker(isStateValid)
    ss.setStatePropagator(makePropagator(integrador))

    si =  ss.getSpaceInformation()
    si.setPropagationStepSize(paso)
    si.setMinMaxControlDuration(1, 10)
    
    start = ss.getStateSpace().allocState()
    start.setX(START[0]); start.setY(START[1]); start.setYaw(START[2])
 
    goal = ss.getStateSpace().allocState()
    goal.setX(GOAL[0]); goal.setY(GOAL[1]); goal.setYaw(GOAL[2])

    ss.setStartAndGoalStates(start, goal, 0.3)

    ss.setPlanner(oc.RRT(si))
    solved = ss.solve(5.0)
    if not ss.haveExactSolutionPath():
        return None
    path = ss.getSolutionPath()
    #path.interpolate()
    controles = [(path.getControl(i)[0], path.getControl(i)[1], path.getControlDurations()[i]) for i in range(path.getControlCount())]
    states = [(s.getX(), s.getY(), s.getYaw()) for s in path.getStates()]
    ##print(ss.haveExactSolutionPath())
    return states, controles


def replayExacto(controles, s0):
    s = np.array(s0, dtype = float)
    choques = 0
    for v, w, T in controles:
        for t in np.linspace(0, T, 21)[1:]:
            p = exacta(s, v, w, t)
            if not isPointValid(p[0], p[1]):
                choques += 1
        s = np.array(exacta(s,v,w,T))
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
    v, w, T = 1, 1, 10
    ref = exacta(s0, v, w, T)
    #print("dt      err_euler   err_rk4")
    dts, errs_e, errs_r = [], [], []
    for dt in [0.5, 0.2, 0.1, 0.05]:
        se = s0.copy()      # estado integrado con Euler
        sr = s0.copy()      # estado integrado con RK4
        for _ in range(round(T / dt)):
            se = euler(se, v, w, dt)
            sr = rk4(sr, v, w, dt)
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

def experimentoOMPL(paso=0.05, N=10):
    for nombre, integ in (("Euler", euler), ("RK4", rk4)):
        errs, chs, tiempos, llega = [], [], [], []
        for _ in range(N):
            t0 = time.time()
            out = planDDR(integ, paso)
            tc = time.time() - t0
            if out is None:
                continue
            states, controles = out
            s_real, choques = replayExacto(controles, START)
            err = math.hypot(s_real[0]-states[-1][0], s_real[1]-states[-1][1])
            errs.append(err); chs.append(choques); tiempos.append(tc)
            llega.append(math.hypot(s_real[0] - GOAL[0], s_real[1] - GOAL[1]) < 0.3)
        success = sum(llega)
        error_medio = np.mean(errs) if errs else float('nan')
        con_choques = sum(c > 0 for c in chs)
        tiempo_medio = np.mean(tiempos) if tiempos else float('nan')
        print("Intentos:", N,"\nIntegrador:", nombre, "\nLlego a la meta:", success, "\nPlanes con solucion:",len(errs), "\nMedia de error:", error_medio)
        print("Ejecuciones con choques:", con_choques, "\nTiempo promedio:", tiempo_medio, "\n")

# states = planDDR()
# animate(states)
experimentoOMPL()
