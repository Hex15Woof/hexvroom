
import pygame
import numpy as np
import math
import random
import os

# ============================================================
# HEX VROOM v0.3.2 — OWL TRACK FIX
# OWL = Self-Learning Driving AI
# GnBS = Good n Bad System
# ============================================================

pygame.init()

WIDTH, HEIGHT = 1400, 850
TRACK_AREA = 850
PANEL_X = 870
FPS = 60

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("HEX VROOM v0.3.2 — OWL")

clock = pygame.time.Clock()

FONT = pygame.font.SysFont("consolas", 17)
SMALL = pygame.font.SysFont("consolas", 13)
BIG = pygame.font.SysFont("consolas", 27, bold=True)

WHITE = (235, 240, 245)
BLACK = (12, 15, 20)
GRAY = (100, 110, 120)
GREEN = (65, 220, 125)
RED = (240, 75, 75)
CYAN = (60, 220, 240)
YELLOW = (255, 215, 70)
BLUE = (75, 145, 255)

# ---------------- CONFIG ----------------

CAR_COUNT = 20
RAY_COUNT = 15
RAY_RANGE = 320

ROAD_WIDTH = 125
HALF_WIDTH = ROAD_WIDTH / 2

MAX_SPEED = 4.5
ACCELERATION = 0.12
FRICTION = 0.993
LATERAL_GRIP = 0.86
TURN_SPEED = 0.055

GENERATION_FRAMES = 5000

INPUTS = RAY_COUNT + 4
HIDDEN = 16
OUTPUTS = 2

SAVE_FILE = "owl_brain.npz"

# ---------------- TRACK DATA ----------------
# Все карты — замкнутые пути без самопересечений.

TRACKS = {
    "1": {
        "name": "OVAL",
        "points": [
            (450, 160),
            (610, 160),
            (740, 240),
            (770, 425),
            (740, 610),
            (610, 690),
            (450, 690),
            (290, 690),
            (160, 610),
            (130, 425),
            (160, 240),
            (290, 160)
        ]
    },

    "2": {
        "name": "WINDING",
        "points": [
            (180, 170),
            (430, 145),
            (680, 180),
            (740, 280),
            (590, 350),
            (700, 450),
            (650, 610),
            (440, 690),
            (220, 640),
            (130, 490),
            (240, 370),
            (140, 260)
        ]
    },

    "3": {
        "name": "HAIRPINS",
        "points": [
            (150, 150),
            (700, 150),
            (700, 300),
            (250, 300),
            (250, 500),
            (700, 500),
            (700, 700),
            (150, 700)
        ]
    },

    "4": {
        "name": "MIXED",
        "points": [
            (170, 170),
            (430, 140),
            (680, 190),
            (740, 340),
            (620, 420),
            (730, 550),
            (610, 690),
            (380, 710),
            (170, 620),
            (120, 450),
            (270, 350),
            (140, 260)
        ]
    }
}


# ---------------- MATH ----------------

def clamp(value, low, high):
    return max(low, min(high, value))


def normalize_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def cross(ax, ay, bx, by):
    return ax * by - ay * bx


# ---------------- TRACK GEOMETRY ----------------

def catmull_rom(points, steps=10):
    """Smooth closed path using Catmull-Rom interpolation."""

    result = []
    count = len(points)

    for i in range(count):
        p0 = points[(i - 1) % count]
        p1 = points[i]
        p2 = points[(i + 1) % count]
        p3 = points[(i + 2) % count]

        for j in range(steps):
            t = j / steps
            t2 = t * t
            t3 = t2 * t

            x = 0.5 * (
                2 * p1[0]
                + (-p0[0] + p2[0]) * t
                + (2*p0[0] - 5*p1[0] + 4*p2[0] - p3[0]) * t2
                + (-p0[0] + 3*p1[0] - 3*p2[0] + p3[0]) * t3
            )

            y = 0.5 * (
                2 * p1[1]
                + (-p0[1] + p2[1]) * t
                + (2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2
                + (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3
            )

            result.append((x, y))

    return result


def make_boundary(points, offset):
    """Create an offset polygon around the centerline."""

    result = []
    count = len(points)

    for i in range(count):
        previous = points[(i - 1) % count]
        following = points[(i + 1) % count]

        dx = following[0] - previous[0]
        dy = following[1] - previous[1]

        length = math.hypot(dx, dy)

        if length == 0:
            length = 1

        nx = -dy / length
        ny = dx / length

        result.append((
            points[i][0] + nx * offset,
            points[i][1] + ny * offset
        ))

    return result


def polygon_area(points):
    area = 0

    for i in range(len(points)):
        a = points[i]
        b = points[(i + 1) % len(points)]
        area += a[0] * b[1] - b[0] * a[1]

    return abs(area) / 2


class Track:
    def __init__(self, data):
        self.name = data["name"]
        self.points = catmull_rom(data["points"], steps=10)

        self.lengths = []
        self.cumulative = [0.0]

        for i in range(len(self.points)):
            a = self.points[i]
            b = self.points[(i + 1) % len(self.points)]
            length = distance(a, b)
            self.lengths.append(length)
            self.cumulative.append(self.cumulative[-1] + length)

        self.length = self.cumulative[-1]

        # Одна геометрия дороги для отрисовки, столкновений и датчиков.
        # Толстая линия + круги на вершинах дают округлённые соединения
        # без самопересекающихся offset-полигонов.
        self.road_surface = pygame.Surface(
            (TRACK_AREA, HEIGHT), pygame.SRCALPHA
        )
        self.road_surface.fill((0, 0, 0, 0))

        pixel_points = [(round(x), round(y)) for x, y in self.points]
        road_color = (255, 255, 255, 255)

        pygame.draw.lines(
            self.road_surface, road_color, True,
            pixel_points, ROAD_WIDTH
        )

        radius = ROAD_WIDTH // 2
        for x, y in pixel_points:
            pygame.draw.circle(
                self.road_surface, road_color, (x, y), radius
            )

        self.road_mask = pygame.mask.from_surface(self.road_surface)

    def nearest(self, x, y):
        best_distance = float("inf")
        best_point = None
        best_tangent = 0
        best_progress = 0

        for i in range(len(self.points)):
            a = self.points[i]
            b = self.points[(i + 1) % len(self.points)]

            dx = b[0] - a[0]
            dy = b[1] - a[1]
            length_sq = dx * dx + dy * dy

            if length_sq == 0:
                continue

            t = clamp(
                ((x - a[0]) * dx + (y - a[1]) * dy) / length_sq,
                0, 1
            )

            px = a[0] + dx * t
            py = a[1] + dy * t
            d = math.hypot(x - px, y - py)

            if d < best_distance:
                best_distance = d
                best_point = (px, py)
                best_tangent = math.atan2(dy, dx)
                best_progress = self.cumulative[i] + self.lengths[i] * t

        return best_distance, best_point, best_tangent, best_progress

    def inside(self, x, y):
        ix, iy = int(x), int(y)
        if ix < 0 or iy < 0 or ix >= TRACK_AREA or iy >= HEIGHT:
            return False
        return bool(self.road_mask.get_at((ix, iy)))

    def ray_distance(self, x, y, angle):
        # Луч проверяет ту же маску, что и столкновения.
        # Шаг 3 px достаточно точный и намного дешевле пересечения
        # каждого луча со всеми рёбрами двух полигонов.
        dx = math.cos(angle)
        dy = math.sin(angle)
        step = 3.0
        distance_now = 0.0

        while distance_now < RAY_RANGE:
            distance_now += step
            px = x + dx * distance_now
            py = y + dy * distance_now

            if not self.inside(px, py):
                return min(distance_now, RAY_RANGE)

        return RAY_RANGE

    def draw(self, surface):
        # Тёмная окантовка, затем сама дорога.
        # Окантовка чуть шире маски только для визуального контура.
        border_width = ROAD_WIDTH + 8
        points = [(round(x), round(y)) for x, y in self.points]

        pygame.draw.lines(
            surface, (165, 170, 175), True, points, border_width
        )
        for point in points:
            pygame.draw.circle(
                surface, (165, 170, 175), point, border_width // 2
            )

        pygame.draw.lines(
            surface, (65, 70, 78), True, points, ROAD_WIDTH
        )
        for point in points:
            pygame.draw.circle(
                surface, (65, 70, 78), point, ROAD_WIDTH // 2
            )

        pygame.draw.lines(
            surface, (100, 105, 110), True, points, 1
        )

        start = points[0]
        pygame.draw.circle(surface, GREEN, start, 7)


# ---------------- NEURAL NETWORK ----------------

class NeuralNetwork:
    def __init__(self):
        self.w1 = np.random.randn(HIDDEN, INPUTS) * 0.25
        self.b1 = np.zeros(HIDDEN)

        self.w2 = np.random.randn(OUTPUTS, HIDDEN) * 0.25
        self.b2 = np.zeros(OUTPUTS)

        self.last_hidden = np.zeros(HIDDEN)
        self.last_output = np.zeros(OUTPUTS)

    def predict(self, inputs):
        x = np.asarray(inputs, dtype=float)

        hidden = np.tanh(self.w1 @ x + self.b1)
        output = np.tanh(self.w2 @ hidden + self.b2)

        self.last_hidden = hidden
        self.last_output = output

        return output

    def clone(self):
        new = NeuralNetwork()

        new.w1 = self.w1.copy()
        new.b1 = self.b1.copy()
        new.w2 = self.w2.copy()
        new.b2 = self.b2.copy()

        return new

    def mutate(self, strength=0.15):
        self.w1 += np.random.randn(*self.w1.shape) * strength
        self.b1 += np.random.randn(*self.b1.shape) * strength

        self.w2 += np.random.randn(*self.w2.shape) * strength
        self.b2 += np.random.randn(*self.b2.shape) * strength

    def save(self, score):
        np.savez(
            SAVE_FILE,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            score=score
        )

    @staticmethod
    def load():
        if not os.path.exists(SAVE_FILE):
            return None, -float("inf")

        try:
            data = np.load(SAVE_FILE)

            brain = NeuralNetwork()

            brain.w1 = data["w1"]
            brain.b1 = data["b1"]
            brain.w2 = data["w2"]
            brain.b2 = data["b2"]

            return brain, float(data["score"])

        except Exception as error:
            print("BRAIN LOAD ERROR:", error)
            return None, -float("inf")


# ---------------- CAR ----------------

class Car:
    def __init__(self, track, brain, index):
        self.track = track
        self.brain = brain
        self.index = index

        start = track.points[0]
        next_point = track.points[1]

        self.angle = math.atan2(
            next_point[1] - start[1],
            next_point[0] - start[0]
        )

        side = (index % 5 - 2) * 9
        forward = (index // 5) * 13

        self.x = (
            start[0]
            - math.sin(self.angle) * side
            + math.cos(self.angle) * forward
        )

        self.y = (
            start[1]
            + math.cos(self.angle) * side
            + math.sin(self.angle) * forward
        )

        self.vx = math.cos(self.angle)
        self.vy = math.sin(self.angle)

        self.speed = 1.0

        self.steering = 0
        self.throttle = 0

        self.reward = 0
        self.penalty = 0

        self.collisions = 0
        self.collision_cooldown = 0

        self.reverse_frames = 0
        self.stuck_frames = 0

        self.slip = 0
        self.offset = 0
        self.heading_error = 0

        self.rays = []

        _, _, _, progress = track.nearest(
            self.x, self.y
        )

        self.previous_progress = progress
        self.total_progress = 0

        self.update_sensors()

    def update_sensors(self):
        d, point, tangent, progress = self.track.nearest(
            self.x, self.y
        )

        self.offset = d

        self.heading_error = normalize_angle(
            tangent - self.angle
        )

        self.rays = []

        for i in range(RAY_COUNT):
            relative = math.radians(
                -135 + i * (270 / (RAY_COUNT - 1))
            )

            angle = self.angle + relative

            ray = self.track.ray_distance(
                self.x, self.y, angle
            )

            self.rays.append(ray / RAY_RANGE)

        velocity_angle = math.atan2(self.vy, self.vx)

        if self.speed > 0.1:
            self.slip = normalize_angle(
                velocity_angle - self.angle
            )
        else:
            self.slip = 0

        inputs = list(self.rays)

        inputs += [
            self.speed / MAX_SPEED,
            self.heading_error / math.pi,
            clamp(self.offset / HALF_WIDTH, 0, 2),
            self.slip / math.pi
        ]

        return inputs, progress, tangent

    def update(self):
        inputs, old_progress, tangent = self.update_sensors()

        output = self.brain.predict(inputs)

        self.steering = float(output[0])
        self.throttle = float(output[1])

        # Do not let throttle become exactly zero
        if abs(self.throttle) < 0.1:
            self.throttle = (
                0.1 if self.throttle >= 0 else -0.1
            )

        # Steering
        turn = (
            self.steering
            * TURN_SPEED
            * (0.35 + self.speed / MAX_SPEED)
        )

        self.angle += turn

        # Acceleration
        acceleration = self.throttle * ACCELERATION

        self.vx += math.cos(self.angle) * acceleration
        self.vy += math.sin(self.angle) * acceleration

        # Lateral grip
        forward_x = math.cos(self.angle)
        forward_y = math.sin(self.angle)

        forward_speed = (
            self.vx * forward_x +
            self.vy * forward_y
        )

        lateral_x = self.vx - forward_x * forward_speed
        lateral_y = self.vy - forward_y * forward_speed

        self.vx = (
            forward_x * forward_speed
            + lateral_x * LATERAL_GRIP
        )

        self.vy = (
            forward_y * forward_speed
            + lateral_y * LATERAL_GRIP
        )

        self.vx *= FRICTION
        self.vy *= FRICTION

        self.speed = math.hypot(self.vx, self.vy)

        if self.speed > MAX_SPEED:
            scale = MAX_SPEED / self.speed

            self.vx *= scale
            self.vy *= scale

            self.speed = MAX_SPEED

        # Move car
        self.x += self.vx
        self.y += self.vy

        # Find position after movement
        d, nearest, tangent, new_progress = (
            self.track.nearest(self.x, self.y)
        )

        # ---------------- WALL COLLISION ----------------

        if not self.track.inside(self.x, self.y):
            self.vx *= 0.55
            self.vy *= 0.55

            self.speed = math.hypot(self.vx, self.vy)

            if self.collision_cooldown <= 0:
                self.collisions += 1
                self.penalty += 1
                self.reward -= 8

                self.collision_cooldown = 18

            # Push back toward centerline
            dx = nearest[0] - self.x
            dy = nearest[1] - self.y

            length = math.hypot(dx, dy)

            if length > 0:
                correction = max(1, min(d - HALF_WIDTH + 3, 12))

                self.x += dx / length * correction
                self.y += dy / length * correction

        if self.collision_cooldown > 0:
            self.collision_cooldown -= 1

        # ---------------- PROGRESS ----------------

        delta = new_progress - self.previous_progress

        if delta < -self.track.length / 2:
            delta += self.track.length

        elif delta > self.track.length / 2:
            delta -= self.track.length

        # Forward movement reward
        if delta > 0:
            self.reward += delta * 0.15
        else:
            self.reward += delta * 0.15

        self.total_progress += delta
        self.previous_progress = new_progress

        # ---------------- REVERSE PENALTY ----------------

        # Determine movement direction relative to track
        forward_velocity = (
            self.vx * math.cos(tangent)
            + self.vy * math.sin(tangent)
        )

        if forward_velocity < -0.15:
            self.reverse_frames += 1

            # Small penalty for reversing
            self.reward -= 0.035

            # Additional penalty for prolonged reverse driving
            if self.reverse_frames > 60:
                self.reward -= 0.12

            if self.reverse_frames % 120 == 0:
                self.penalty += 1

        else:
            self.reverse_frames = max(
                0, self.reverse_frames - 2
            )

        # ---------------- OTHER REWARDS ----------------

        if d < HALF_WIDTH * 0.45:
            self.reward += 0.012

        if abs(self.slip) > math.radians(50):
            self.reward -= 0.025

        if self.speed < 0.15:
            self.stuck_frames += 1
        else:
            self.stuck_frames = 0

        if self.stuck_frames > 180:
            self.reward -= 0.5
            self.stuck_frames = 0

    def draw(self, surface, leader=False):
        color = YELLOW if leader else (
            75, 145 + self.index % 80, 220
        )

        pygame.draw.circle(
            surface,
            color,
            (int(self.x), int(self.y)),
            9
        )

        nose = (
            self.x + math.cos(self.angle) * 14,
            self.y + math.sin(self.angle) * 14
        )

        pygame.draw.line(
            surface,
            WHITE,
            (self.x, self.y),
            nose,
            3
        )

    def draw_rays(self, surface):
        for i, ray in enumerate(self.rays):
            relative = math.radians(
                -135 + i * (270 / (RAY_COUNT - 1))
            )

            angle = self.angle + relative

            length = ray * RAY_RANGE

            end = (
                self.x + math.cos(angle) * length,
                self.y + math.sin(angle) * length
            )

            pygame.draw.line(
                surface,
                CYAN,
                (self.x, self.y),
                end,
                1
            )


# ---------------- EVOLUTION ----------------

class Simulation:
    def __init__(self, track):
        self.track = track

        saved, score = NeuralNetwork.load()

        if saved is None:
            self.master = NeuralNetwork()
            self.best_score = -float("inf")
            print("NEW OWL BRAIN")
        else:
            self.master = saved
            self.best_score = score
            print("OWL BRAIN LOADED:", score)

        self.generation = 1
        self.frame = 0

        self.cars = []
        self.create_generation()

    def create_generation(self):
        self.cars = []

        for i in range(CAR_COUNT):
            brain = self.master.clone()

            if i != 0:
                brain.mutate(
                    0.12 + random.random() * 0.13
                )

            self.cars.append(
                Car(self.track, brain, i)
            )

        self.frame = 0

    def update(self):
        self.frame += 1

        for car in self.cars:
            car.update()

        if self.frame >= GENERATION_FRAMES:
            self.finish_generation()

    def finish_generation(self):
        winner = max(
            self.cars,
            key=lambda car: car.reward
        )

        self.master = winner.brain.clone()

        score = winner.reward

        if score > self.best_score:
            self.best_score = score
            self.master.save(score)

            print("NEW RECORD:", round(score, 2))

        print(
            "GEN:", self.generation,
            "| SCORE:", round(score, 2),
            "| COLLISIONS:", winner.collisions,
            "| PENALTIES:", winner.penalty
        )

        self.generation += 1
        self.create_generation()

    def leader(self):
        return max(
            self.cars,
            key=lambda car: car.reward
        )


# ---------------- DRAWING ----------------

def draw_text(surface, text, x, y, color=WHITE, font=FONT):
    image = font.render(str(text), True, color)
    surface.blit(image, (x, y))


def draw_network(surface, brain):
    # Схема занимает только нижнюю секцию правой панели.
    x_input = 925
    x_hidden = 1090
    x_output = 1300

    inputs = [
        (x_input, 635 + i * 9)
        for i in range(INPUTS)
    ]

    hidden = [
        (x_hidden, 630 + i * 9)
        for i in range(HIDDEN)
    ]

    outputs = [
        (x_output, 685),
        (x_output, 730)
    ]

    for h in range(HIDDEN):
        for i in range(INPUTS):
            weight = brain.w1[h, i]
            color = GREEN if weight >= 0 else RED
            pygame.draw.line(
                surface, color, inputs[i], hidden[h], 1
            )

    for o in range(OUTPUTS):
        for h in range(HIDDEN):
            weight = brain.w2[o, h]
            color = GREEN if weight >= 0 else RED
            pygame.draw.line(
                surface, color, hidden[h], outputs[o], 1
            )

    for pos in inputs:
        pygame.draw.circle(surface, CYAN, pos, 3)

    for i, pos in enumerate(hidden):
        activation = brain.last_hidden[i]
        color = GREEN if activation >= 0 else RED
        pygame.draw.circle(surface, color, pos, 5)

    for pos in outputs:
        pygame.draw.circle(surface, YELLOW, pos, 8)

    draw_text(surface, "INPUTS", 900, 610, CYAN, SMALL)
    draw_text(surface, "HIDDEN", 1060, 610, GREEN, SMALL)
    draw_text(surface, "OUTPUT", 1260, 650, YELLOW, SMALL)


def draw_panel(sim):
    pygame.draw.rect(
        screen, (20, 24, 31),
        (TRACK_AREA, 0, WIDTH - TRACK_AREA, HEIGHT)
    )

    pygame.draw.line(
        screen, (70, 80, 95),
        (TRACK_AREA, 0), (TRACK_AREA, HEIGHT), 2
    )

    leader = sim.leader()

    draw_text(screen, "HEX VROOM v0.3.2", PANEL_X, 18, CYAN, BIG)
    draw_text(
        screen, "OWL — SELF-LEARNING DRIVER",
        PANEL_X, 55, WHITE, SMALL
    )

    draw_text(screen, f"TRACK: {sim.track.name}", PANEL_X, 90, YELLOW)
    draw_text(screen, f"GENERATION: {sim.generation}", PANEL_X, 125)
    draw_text(screen, f"CARS: {CAR_COUNT}", PANEL_X, 155)
    draw_text(
        screen, f"FRAME: {sim.frame}/{GENERATION_FRAMES}",
        PANEL_X, 185
    )

    draw_text(screen, "LEADER", PANEL_X, 220, YELLOW)
    draw_text(screen, f"CAR #{leader.index + 1}", PANEL_X, 250)
    draw_text(screen, f"REWARD: {leader.reward:.2f}", PANEL_X, 280, GREEN)
    draw_text(screen, f"SPEED: {leader.speed:.2f}", PANEL_X, 310)
    draw_text(screen, f"COLLISIONS: {leader.collisions}", PANEL_X, 340, RED)
    draw_text(screen, f"PENALTIES: {leader.penalty}", PANEL_X, 370, RED)
    draw_text(screen, f"STEERING: {leader.steering:.2f}", PANEL_X, 400)
    draw_text(screen, f"THROTTLE: {leader.throttle:.2f}", PANEL_X, 430)
    draw_text(
        screen, f"REVERSE FRAMES: {leader.reverse_frames}",
        PANEL_X, 460
    )
    draw_text(screen, f"OFFSET: {leader.offset:.1f}", PANEL_X, 490)
    draw_text(
        screen, f"SLIP: {math.degrees(leader.slip):.1f} deg",
        PANEL_X, 520
    )
    draw_text(
        screen, f"BEST SCORE: {sim.best_score:.2f}",
        PANEL_X, 550, GREEN
    )

    # Отдельная нижняя зона: схема больше не пересекается с диагностикой.
    pygame.draw.line(
        screen, (70, 80, 95), (TRACK_AREA + 15, 585),
        (WIDTH - 15, 585), 1
    )
    draw_text(screen, "NEURAL NETWORK", PANEL_X, 590, CYAN)
    draw_network(screen, leader.brain)

    draw_text(
        screen, "GREEN = positive weights",
        PANEL_X, 790, GREEN, SMALL
    )
    draw_text(
        screen, "RED = negative weights",
        PANEL_X, 808, RED, SMALL
    )
    draw_text(screen, "ESC = quit", PANEL_X, 828, GRAY, SMALL)


# ---------------- MENU ----------------

def choose_track():
    while True:
        screen.fill(BLACK)

        draw_text(
            screen, "HEX VROOM v0.3.2",
            400, 130, CYAN, BIG
        )

        draw_text(
            screen, "OWL — TRACK SELECTION",
            400, 180, WHITE
        )

        draw_text(
            screen, "SELECT TRACK:",
            400, 260, YELLOW
        )

        options = [
            "1 — OVAL",
            "2 — WINDING",
            "3 — HAIRPINS",
            "4 — MIXED"
        ]

        for i, option in enumerate(options):
            draw_text(
                screen,
                option,
                430,
                320 + i * 40
            )

        draw_text(
            screen, "Press 1-4",
            400, 520, GREEN
        )

        draw_text(
            screen, "ESC — quit",
            400, 560, GRAY
        )

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    raise SystemExit

                for key in TRACKS:
                    if event.unicode == key:
                        return Track(TRACKS[key])

        clock.tick(30)


# ---------------- MAIN ----------------

def main():
    track = choose_track()
    sim = Simulation(track)

    running = True

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        sim.update()

        screen.fill((15, 18, 23))

        track.draw(screen)

        leader = sim.leader()

        for car in sim.cars:
            car.draw(
                screen,
                leader=(car is leader)
            )

        leader.draw_rays(screen)

        draw_panel(sim)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

