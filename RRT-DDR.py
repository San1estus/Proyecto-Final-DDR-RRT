import argparse
import math
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.collections import LineCollection
import os

from ompl import base as ob
from ompl import control as oc
from ompl import util as ou

ou.setLogLevel(ou.LOG_WARN)

# --------------------------------------------------------------------------
# Parámetros
# --------------------------------------------------------------------------
# Obstáculos: círculos (cx, cy, radio) y rectángulos (x, y, ancho, alto)
CIRCLES = [(0.0, 0.0, 1.2)]
RECTS = [(3.0, -8.0, 1.5, 14.0)]
WORLD = [-10, 10, -10, 10]            # xmin, xmax, ymin, ymax

V_MAX = 1.0                           # límite de velocidad de cada rueda

START = (-5.0, -5.0, 0.0)             # configuraciones por defecto (x, y, theta)
GOAL = (8.0, 8.0, 1.0)
GOAL_TOL = 0.3                        # tolerancia de la meta (mide x, y y theta)

ROBOT_RADIUS = 1.0                    # radio usado para colisiones
WHEEL_LENGTH = 0.7
WHEEL_WIDTH = 0.2                     # se agrega para las colisiones
B = 1.0                               # distancia el centro y las ruedas, es lo mismo que el radio del robot, pero se deja para la dinámica diferencial

PASO = 0.1                            # paso de propagación
TIEMPO_MAX = 10.0                     # tiempo máximo de planeación
SPEED = 2                             # cuadros que se saltan al animar 

GIF_DPI = 60                          # resolución del GIF  
# Normaliza los angulos al intervalo [-pi, pi)
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

# --------------------------------------------------------------------------
# Robot
# --------------------------------------------------------------------------
class Robot:
    def __init__(self, x, y, theta, B, radius):
        self.x, self.y, self.theta = x, y, theta
        self.B = B
        self.radius = radius

    # Sistema dinámico e integradores
    def dynamics(self, state, control):
        theta = state[2]
        wr, wl = control
        v = (wr + wl) / 2
        w = (wr - wl) / (2 * self.B)
        return np.array([v * math.cos(theta), v * math.sin(theta), w])

    def integrate(self, state, control, dt, method="rk4"):
        if method == "euler":
            return self.euler(state, control, dt)
        if method == "rk4":
            return self.rk4(state, control, dt)
        raise ValueError(f"Método de integración no soportado: {method}")

    def euler(self, state, control, dt):
        return state + dt * self.dynamics(state, control)

    def rk4(self, state, control, dt):
        k1 = self.dynamics(state, control)
        k2 = self.dynamics(state + dt / 2 * k1, control)
        k3 = self.dynamics(state + dt / 2 * k2, control)
        k4 = self.dynamics(state + dt * k3, control)
        return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    # Dibujo
    def wheelVertices(self, side):
        cx, cy = side * self.B, 0
        local = np.array([
            [cx - WHEEL_WIDTH / 2, cy - WHEEL_LENGTH / 2],
            [cx + WHEEL_WIDTH / 2, cy - WHEEL_LENGTH / 2],
            [cx + WHEEL_WIDTH / 2, cy + WHEEL_LENGTH / 2],
            [cx - WHEEL_WIDTH / 2, cy + WHEEL_LENGTH / 2],
        ])

        a = self.theta + math.pi / 2          # ruedas alineadas con la dirección
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return local @ R.T + np.array([self.x, self.y])

    def draw(self, ax):
        self.body = Circle((self.x, self.y), self.radius, color="tab:blue", alpha=0.7)
        ax.add_patch(self.body)
        self.direction, = ax.plot(
            [self.x, self.x + self.radius * math.cos(self.theta)],
            [self.y, self.y + self.radius * math.sin(self.theta)],
            color="tab:red", linewidth=2)
        self.left_wheel = Polygon(self.wheelVertices(-1), closed=True, color="tab:gray")
        self.right_wheel = Polygon(self.wheelVertices(1), closed=True, color="tab:gray")
        ax.add_patch(self.left_wheel)
        ax.add_patch(self.right_wheel)

    def update(self, state):
        self.x, self.y, self.theta = state
        self.body.center = (self.x, self.y)
        self.direction.set_data(
            [self.x, self.x + self.radius * math.cos(self.theta)],
            [self.y, self.y + self.radius * math.sin(self.theta)])
        self.left_wheel.set_xy(self.wheelVertices(-1))
        self.right_wheel.set_xy(self.wheelVertices(1))


# --------------------------------------------------------------------------
# Entorno y detector de colisiones
# --------------------------------------------------------------------------
class Environment:
    def __init__(self, world, circles, rectangles):
        self.world = world
        self.circles = circles
        self.rectangles = rectangles

    def distToRect(self, px, py, rx, ry, w, h):
        dx = max(rx - px, 0.0, px - (rx + w))
        dy = max(ry - py, 0.0, py - (ry + h))
        if dx == 0.0 and dy == 0.0:
            return -1.0                       # el punto está dentro del rectángulo, -1 para debug
        return math.hypot(dx, dy)

    # Consideramos un circulo de radio "radius" y ruedas de ancho WHEEL_WIDTH
    def isPointValid(self, x, y, robot_radius):
        d = min(x - self.world[0], self.world[1] - x,
                y - self.world[2], self.world[3] - y)
        for cx, cy, r in self.circles:
            d = min(d, math.hypot(x - cx, y - cy) - r)
        for px, py, w, h in self.rectangles:
            d = min(d, self.distToRect(x, y, px, py, w, h))
        return d >= robot_radius+WHEEL_WIDTH 

    def isStateValid(self, state, robot_radius):
        return self.isPointValid(state.getX(), state.getY(), robot_radius)

    def draw(self, ax):
        for cx, cy, r in self.circles:
            ax.add_patch(Circle((cx, cy), r, color="green"))
        for rx, ry, w, h in self.rectangles:
            ax.add_patch(Rectangle((rx, ry), w, h, color="gray"))


# --------------------------------------------------------------------------
# Solución analítica (para comparar integradores)
# --------------------------------------------------------------------------
def exacta(s, wr, wl, t):
    x, y, th = s
    v = (wr + wl) / 2
    w = (wr - wl) / (2 * B)
    if abs(w) < 1e-9:
        return (x + v * t * math.cos(th), y + v * t * math.sin(th), th)
    return (x + v / w * (math.sin(th + w * t) - math.sin(th)), y - v / w * (math.cos(th + w * t) - math.cos(th)), th + w * t)

# --------------------------------------------------------------------------
# Planeación con OMPL
# --------------------------------------------------------------------------
def integrateDuration(robot, state, control, duration, paso, integrador):
    n_steps = int(duration // paso)
    remainder = duration - n_steps * paso
    for _ in range(n_steps):
        state = robot.integrate(state, control, paso, integrador)
    if remainder > 1e-10:
        state = robot.integrate(state, control, remainder, integrador)
    return state

def makePropagator(robot, integrador, paso, log = None):
    def propagate(state, control, duration, result):
        current = np.array([state.getX(), state.getY(), state.getYaw()])
        new = integrateDuration(robot, current, (control[0], control[1]), duration, paso, integrador)
        if log is not None:
            log.append((current[0], current[1], new[0], new[1]))
        
        result.setX(new[0])
        result.setY(new[1])
        result.setYaw(wrap(new[2]))       # sin esto OMPL puede dar falsos positivos
    return propagate

def buildChains(log, environment, radius):
    chains = []
    prev_end = None
    for x0, y0, x1, y1 in log:
        if not environment.isPointValid(x1, y1, radius):
            prev_end = None
            continue
        if prev_end is not None and abs(x0 - prev_end[0]) < 1e-12 and abs(y0 - prev_end[1]) < 1e-12:
            chains[-1].append((x1, y1))
        else:
            chains.append([(x0, y0), (x1, y1)])
        prev_end = (x1, y1)
    return chains

def planDDR(robot, environment, start, goal, integrador="rk4", paso=PASO, tiempo=TIEMPO_MAX, log=None):
    space = ob.SE2StateSpace()
    bounds = ob.RealVectorBounds(2)
    bounds.setLow(environment.world[0])
    bounds.setHigh(environment.world[1])
    space.setBounds(bounds)

    cSpace = oc.RealVectorControlSpace(space, 2)
    cb = ob.RealVectorBounds(2)
    cb.setLow(-V_MAX)
    cb.setHigh(V_MAX)
    cSpace.setBounds(cb)

    ss = oc.SimpleSetup(cSpace)
    ss.setStateValidityChecker(lambda s: environment.isStateValid(s, robot.radius))
    ss.setStatePropagator(makePropagator(robot, integrador, paso, log))

    si = ss.getSpaceInformation()
    si.setPropagationStepSize(paso)
    si.setMinMaxControlDuration(1, 10)

    s0 = space.allocState()
    s0.setX(start[0]); s0.setY(start[1]); s0.setYaw(wrap(start[2]))
    g = space.allocState()
    g.setX(goal[0]); g.setY(goal[1]); g.setYaw(wrap(goal[2]))
    ss.setStartAndGoalStates(s0, g, GOAL_TOL)

    ss.setPlanner(oc.RRT(si))
    ss.solve(tiempo)
    if not ss.haveExactSolutionPath():
        return None

    path = ss.getSolutionPath()
    durs = path.getControlDurations()
    controles = [(path.getControl(i)[0], path.getControl(i)[1], durs[i]) for i in range(path.getControlCount())]
    states = [(s.getX(), s.getY(), s.getYaw()) for s in path.getStates()]
    return states, controles


def replayControls(robot, controles, s0, paso=PASO, method="rk4"):
    s = np.array(s0, dtype=float)
    states = [s.copy()]
    for wr, wl, dur in controles:
        for _ in range(round(dur / paso)):    # OMPL da duraciones múltiplos del paso
            s = robot.integrate(s, (wr, wl), paso, method)
            states.append(s.copy())
    return states

# Para comparar integradores, reproducir la trayectoria con la dinámica exacta y contar choques
def replayExacto(environment, robot, controles, s0):
    s = np.array(s0, dtype=float)
    choques = 0
    for wr, wl, T in controles:
        for t in np.linspace(0, T, 21)[1:]:
            p = exacta(s, wr, wl, t)
            if not environment.isPointValid(p[0], p[1], robot.radius):
                choques += 1
        s = np.array(exacta(s, wr, wl, T))
    return s, choques

# --------------------------------------------------------------------------
# Simulador interactivo
# --------------------------------------------------------------------------
class App:
    HELP = ("Clic izq.: inicio | Clic der.: meta (2do clic = orientación) | " "Enter: planear | r: limpiar | s: captura | g: guardar GIF")

    def __init__(self, env, robot, integrador="rk4", paso=PASO):
        self.env, self.robot = env, robot
        self.integrador, self.paso = integrador, paso
        self.pose = {"start": tuple(START), "goal": tuple(GOAL)}
        self.wait_angle = {"start": False, "goal": False}   # ¿falta el clic de orientación?
        self.anim = None
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        env.draw(self.ax)
        robot.draw(self.ax)
        self.tree = LineCollection([], colors="#8ab4f8", linewidths=0.6, zorder=1)
        self.ax.add_collection(self.tree)
        self.sol, = self.ax.plot([], [], color="gold", linewidth=3.5, zorder=4)
        self.marker = {
            "start": self.ax.plot([], [], "go", markersize=10, label="Inicio")[0],
            "goal": self.ax.plot([], [], "ro", markersize=10, label="Meta")[0]}
        self.arrow = {
            "start": self.ax.plot([], [], color="green", linewidth=2)[0],
            "goal": self.ax.plot([], [], color="red", linewidth=2)[0]}
        self.trail, = self.ax.plot([], [], "-", color="tab:orange")
        self.ax.set_xlim(env.world[0], env.world[1])
        self.ax.set_ylim(env.world[2], env.world[3])
        self.ax.set_aspect("equal")
        self.ax.legend(loc="upper left")

        for key in ("start", "goal"):
            self.showPose(key)
        self.robot.update(self.pose["start"])

        self.fig.canvas.mpl_connect("button_press_event", self.onClick)
        self.fig.canvas.mpl_connect("key_press_event", self.onKey)
        self.status(self.HELP)

    # Utilidades de dibujo 
    def status(self, msg):
        self.ax.set_title(msg, fontsize=9)
        self.fig.canvas.draw_idle()

    def showPose(self, key, length=1.0):
        pose = self.pose[key]
        if pose is None:
            self.marker[key].set_data([], [])
            self.arrow[key].set_data([], [])
            return
        x, y, th = pose
        self.marker[key].set_data([x], [y])
        self.arrow[key].set_data([x, x + length * math.cos(th)],
                                 [y, y + length * math.sin(th)])

    # Eventos 
    def onClick(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode != "":
            return
        if event.button == 1:
            key = "start"
        elif event.button == 3:
            key = "goal"
        else:
            return

        if self.wait_angle[key]:                            # 2do clic: orientación
            x, y, _ = self.pose[key]
            ang = math.atan2(event.ydata - y, event.xdata - x)
            self.pose[key] = (x, y, ang)
            self.wait_angle[key] = False
        else:                                               # 1er clic: posición
            if not self.env.isPointValid(event.xdata, event.ydata, self.robot.radius):
                self.status("Ese punto está en colisión, elige otro")
                return
            self.clearPlan()
            self.pose[key] = (event.xdata, event.ydata, 0.0)
            self.wait_angle[key] = True
        self.showPose(key)
        if key == "start":
            self.robot.update(self.pose["start"])
        self.status(self.HELP)

    def onKey(self, event):
        if event.key == "enter":
            self.planAndAnimate()
        elif event.key == "r":
            self.reset()
        elif event.key == "s":
            self.fig.savefig("captura.png", dpi=200)
            self.status("Captura guardada en captura.png")
        elif event.key == "g":
            self.saveGif()
    # Acciones
    def stopAnimation(self):
        if self.anim is not None:
            if self.anim.event_source is not None:
                self.anim.event_source.stop()
            self.anim = None

    def reset(self):
        self.clearPlan()
        self.pose = {"start": None, "goal": None}
        self.wait_angle = {"start": False, "goal": False}
        for key in ("start", "goal"):
            self.showPose(key)
        self.trail.set_data([], [])
        self.status("Limpio. Elige inicio (clic izq.) y meta (clic der.)")

    def clearPlan(self):
        self.stopAnimation()
        self.tree.set_segments([])
        self.sol.set_data([], [])
        self.trail.set_data([], [])

    def planAndAnimate(self):
        if None in self.pose.values() or any(self.wait_angle.values()):
            self.status("Falta elegir inicio y meta (con su orientación)")
            return
        self.clearPlan()
        self.status("Planificando...")
        self.fig.canvas.flush_events()

        log = []
        out = planDDR(self.robot, self.env, self.pose["start"], self.pose["goal"],
                      self.integrador, self.paso, log=log)
        if out is None:
            self.status("Sin solución en el tiempo dado. Enter para reintentar")
            return
        _, controles = out
        chains = buildChains(log, self.env, self.robot.radius)
        traj = replayControls(self.robot, controles, self.pose["start"],
                              self.paso, self.integrador)
        xs = [s[0] for s in traj]
        ys = [s[1] for s in traj]

        G, H = 80, 12
        N = len(chains)

        def update(k):
            if k < G:
                n = int(N * (k + 1) / G)
                self.tree.set_segments(chains[:n])
                self.sol.set_data([], [])
                self.trail.set_data([], [])
                self.robot.update(traj[0])
            elif k < G + H:
                self.tree.set_segments(chains)
                self.sol.set_data(xs, ys)
                self.trail.set_data([], [])
                self.robot.update(traj[0])
            else:
                i = min((k - G - H) * SPEED, len(traj) - 1)
                self.robot.update(traj[i])
                self.trail.set_data(xs[:i + 1], ys[:i + 1])
            return (self.tree, self.sol, self.trail, self.robot.body, self.robot.direction,
                    self.robot.left_wheel, self.robot.right_wheel)

        frames = G + H + math.ceil(len(traj) / SPEED)
        self.anim = FuncAnimation(self.fig, update, frames=frames, interval=50, repeat=False)
        self.status(f"Solución: {len(controles)} controles, {len(traj) * self.paso:.0f} s "
                    "| Enter: replanear | r: limpiar | s: captura|g: guardar GIF")
        self.fig.canvas.draw_idle()

    def saveGif(self):
        if self.anim is None:
            self.status("Primero planea (Enter) para tener una animación que guardar")
            return
        nombre = time.strftime("simulacion_%Y%m%d_%H%M%S.gif")
        self.status(f"Guardando {nombre}... (puede tardar un minuto)")
        self.fig.canvas.flush_events()
        if self.anim.event_source is not None:
            self.anim.event_source.stop()
        self.anim.save(nombre, writer="pillow", fps=20, dpi=GIF_DPI)
        self.status(f"GIF guardado en {os.path.abspath(nombre)}")
    def run(self):
        
        plt.show()


# --------------------------------------------------------------------------
# Experimentos para el reporte
# --------------------------------------------------------------------------
def experimentoIntegradores(robot):
    s0 = np.array([0.0, 0.0, 0.0])
    wr, wl, T = 1.0, 0.2, 10.0
    ref = exacta(s0, wr, wl, T)
    dts, errs_e, errs_r = [], [], []
    for dt in [0.5, 0.2, 0.1, 0.05]:
        se, sr = s0.copy(), s0.copy()
        for _ in range(round(T / dt)):
            se = robot.integrate(se, (wr, wl), dt, "euler")
            sr = robot.integrate(sr, (wr, wl), dt, "rk4")
        dts.append(dt)
        errs_e.append(math.hypot(se[0] - ref[0], se[1] - ref[1]))
        errs_r.append(math.hypot(sr[0] - ref[0], sr[1] - ref[1]))
        print(f"dt={dt:<5} err_euler={errs_e[-1]:.5f}  err_rk4={errs_r[-1]:.2e}")

    plt.figure()
    plt.loglog(dts, errs_e, "o-", label="Euler")
    plt.loglog(dts, errs_r, "s-", label="RK4")
    plt.xlabel("dt (s)")
    plt.ylabel("Error de posición final (m)")
    plt.grid(True, which="both")
    plt.legend()
    plt.savefig("integradores.png", dpi=200)

    for nombre, errs in (("EULER", errs_e), ("RUNGE-KUTTA", errs_r)):
        for i in range(len(dts) - 1):
            p = math.log(errs[i] / errs[i + 1]) / math.log(dts[i] / dts[i + 1])
            print(f"pendiente {nombre} ({dts[i]} -> {dts[i + 1]}): {p:.2f}")
    plt.show()


def experimentoOMPL(robot, env, paso=0.5, N=10):
    for nombre in ("euler", "rk4"):
        errs, chs, tiempos, llega = [], [], [], []
        for _ in range(N):
            t0 = time.time()
            out = planDDR(robot, env, START, GOAL, nombre, paso)
            tc = time.time() - t0
            if out is None:
                continue
            states, controles = out
            s_real, choques = replayExacto(env, robot, controles, START)
            errs.append(math.hypot(s_real[0] - states[-1][0], s_real[1] - states[-1][1]))
            chs.append(choques)
            tiempos.append(tc)
            llega.append(math.hypot(s_real[0] - GOAL[0], s_real[1] - GOAL[1]) < GOAL_TOL)
        if not errs:
            print(f"{nombre}: sin soluciones en {N} intentos\n")
            continue
        print(f"Integrador: {nombre} | paso {paso} | intentos {N}")
        print(f"  Planes con solución: {len(errs)}")
        print(f"  Llegan a la meta (ejecución real): {sum(llega)}")
        print(f"  Ejecuciones con choques: {sum(c > 0 for c in chs)}")
        print(f"  Error medio final: {np.mean(errs):.3g} m")
        print(f"  Tiempo medio de planeación: {np.mean(tiempos):.2f} s\n")


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RRT para robot diferencial con OMPL")
    ap.add_argument("--integradores", action="store_true", help="experimento Euler vs RK4")
    ap.add_argument("--tiempo", help="Aumentar/disminuir el tiempo de ejecucion del RRT")
    ap.add_argument("--ompl", action="store_true", help="Euler vs RK4 dentro del RRT")
    ap.add_argument("--paso", type=float, default=0.5, help="paso para --ompl")
    ap.add_argument("--n", type=int, default=10, help="corridas para --ompl")
    args = ap.parse_args()

    env = Environment(WORLD, CIRCLES, RECTS)
    robot = Robot(START[0], START[1], START[2], B=B, radius=ROBOT_RADIUS)

    if args.integradores:
        experimentoIntegradores(robot)
    elif args.ompl:
        experimentoOMPL(robot, env, args.paso, args.n)
    else:
        TIEMPO_MAX = float(args.tiempo) if args.tiempo is not None else TIEMPO_MAX
        app = App(env, robot)
        app.run()