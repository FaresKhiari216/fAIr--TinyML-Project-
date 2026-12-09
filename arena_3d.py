"""Orthographic 3D renderer for the simulator's existing arena coordinates."""

from math import cos, radians, sin, tau

import pygame

from robot_face import FACE_COLUMNS, FACE_ROWS, SCREEN_COLOR, SCREEN_EDGE, face_pixels


ELEVATION = radians(48)
LIGHT = pygame.Vector3(-0.45, -0.55, 0.75).normalize()
FLOOR_COLOR = "#1c2e35"
GRID_COLOR = "#29414a"
EDGE_COLOR = "#405a62"


class View3D:
    def __init__(self, arena):
        self.arena = arena
        self.azimuth = -17.0
        self._prepared_angle = None

    def orbit(self, direction, seconds):
        if direction:
            self.azimuth = (self.azimuth + direction * 65 * seconds) % 360

    def draw(self, surface, obstacles, robots, pulses, beam):
        arena = self.arena
        if self.azimuth != self._prepared_angle:
            self._prepare(obstacles)
        camera = self._camera
        previous_clip = surface.get_clip()
        surface.set_clip(arena)
        surface.blit(self._ground, arena.topleft, arena)

        for robot, _ in robots:
            shadow = [(robot.position.x + 25 * cos(i * tau / 24),
                       robot.position.y + 24 * sin(i * tau / 24), 0) for i in range(24)]
            pygame.draw.polygon(surface, "#122128", [camera.point(point) for point in shadow])

        scene = Mesh(camera)
        scene.faces.extend(self._obstacle_faces)
        for robot, color in robots:
            add_robot(scene, robot, color)

        origin, end, distance, beam_color = beam
        scene.track(origin, end, 13, beam_color)
        if distance is not None:
            scene.box(end.x - 3, end.x + 3, end.y - 3, end.y + 3, 11, 17, beam_color)
        for pulse, color in pulses:
            start = pulse.position - pulse.direction * 13
            scene.track(start, pulse.position, 15, color, width=2)
            x, y = pulse.position
            scene.box(x - 3, x + 3, y - 3, y + 3, 12, 18, color)
        scene.draw(surface)
        pygame.draw.rect(surface, EDGE_COLOR, arena, width=1)
        surface.set_clip(previous_clip)
        return [camera.point((robot.position.x, robot.position.y, 37)) for robot, _ in robots]

    def _prepare(self, obstacles):
        arena = self.arena
        self._camera = camera = Projection(arena, self.azimuth)
        self._ground = ground = pygame.Surface((arena.right, arena.bottom))
        ground.fill("#111e24", arena)
        scene = Mesh(camera)
        scene.box(arena.left, arena.right, arena.top, arena.bottom, -9, 0, "#32464f")
        scene.draw(ground)
        floor = [camera.point(point) for point in corners(arena, 0)]
        pygame.draw.polygon(ground, FLOOR_COLOR, floor)
        for x in range(arena.left + 24, arena.right, 24):
            pygame.draw.aaline(ground, GRID_COLOR, camera.point((x, arena.top, 0)),
                               camera.point((x, arena.bottom, 0)))
        for y in range(arena.top + 24, arena.bottom, 24):
            pygame.draw.aaline(ground, GRID_COLOR, camera.point((arena.left, y, 0)),
                               camera.point((arena.right, y, 0)))
        pygame.draw.aalines(ground, EDGE_COLOR, True, floor)

        for obstacle in obstacles:
            scene.box(obstacle.left, obstacle.right, obstacle.top, obstacle.bottom, 0, 40, "#57717c")
            scene.box(obstacle.left, obstacle.right, obstacle.top, obstacle.bottom, 40, 44, "#78929a")
        self._obstacle_faces = scene.faces
        self._prepared_angle = self.azimuth


def corners(rect, z):
    return ((rect.left, rect.top, z), (rect.right, rect.top, z),
            (rect.right, rect.bottom, z), (rect.left, rect.bottom, z))


class Projection:
    def __init__(self, arena, azimuth):
        angle = radians(azimuth)
        sine, cosine = sin(angle), cos(angle)
        self.right = pygame.Vector3(cosine, -sine, 0)
        self.down = pygame.Vector3(sine * sin(ELEVATION), cosine * sin(ELEVATION), -cos(ELEVATION))
        self.eye = pygame.Vector3(sine * cos(ELEVATION), cosine * cos(ELEVATION), sin(ELEVATION))

        bounds = [pygame.Vector3(point) for height in (-9, 44) for point in corners(arena, height)]
        xs = [point.dot(self.right) for point in bounds]
        ys = [point.dot(self.down) for point in bounds]
        self.scale = min((arena.width - 54) / (max(xs) - min(xs)),
                         (arena.height - 42) / (max(ys) - min(ys)))
        self.offset = (arena.centerx - (min(xs) + max(xs)) * self.scale / 2,
                       arena.centery - (min(ys) + max(ys)) * self.scale / 2)

    def point(self, point):
        vector = pygame.Vector3(point)
        return (round(self.offset[0] + self.scale * vector.dot(self.right)),
                round(self.offset[1] + self.scale * vector.dot(self.down)))


class Mesh:
    def __init__(self, camera):
        self.camera = camera
        self.faces = []

    def face(self, points, color, lit=True, details=()):
        points = [pygame.Vector3(point) for point in points]
        normal = (points[1] - points[0]).cross(points[2] - points[0])
        if normal.dot(self.camera.eye) <= 0:
            return
        depth = sum(point.dot(self.camera.eye) for point in points) / len(points)
        if lit:
            light = 0.62 + 0.38 * max(0, normal.normalize().dot(LIGHT))
            color = tuple(round(channel * light) for channel in pygame.Color(color)[:3])
        decoration = [([self.camera.point(point) for point in shape], ink) for shape, ink in details]
        self.faces.append((depth, [self.camera.point(point) for point in points], color, decoration))

    def box(self, left, right, top, bottom, low, high, color, transform=None):
        points = [(left, top, low), (right, top, low), (right, bottom, low), (left, bottom, low),
                  (left, top, high), (right, top, high), (right, bottom, high), (left, bottom, high)]
        if transform is not None:
            points = [transform(point) for point in points]
        for indices in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.face([points[index] for index in indices], color)

    def track(self, start, end, height, color, width=0.9):
        length = start.distance_to(end)
        if length == 0:
            return
        count = max(1, round(length / 16))
        side = (end - start).normalize().rotate(90) * width
        for index in range(count):
            a = start.lerp(end, index / count)
            b = start.lerp(end, (index + 1) / count)
            self.face([(p.x, p.y, height) for p in (a - side, b - side, b + side, a + side)],
                      color, lit=False)

    def draw(self, surface):
        for _, points, color, details in sorted(self.faces, key=lambda face: face[0]):
            pygame.draw.polygon(surface, color, points)
            for shape, ink in details:
                pygame.draw.polygon(surface, ink, shape)
        self.faces.clear()


def add_robot(mesh, robot, body_color):
    forward = robot.forward

    def place(point):
        x, y, z = point
        return (robot.position.x + forward.x * x - forward.y * y,
                robot.position.y + forward.y * x + forward.x * y, z)

    for y, phase in ((-16, robot.left_tread), (16, robot.right_tread)):
        add_wheel(mesh, y, phase, place)
    mesh.box(-17, 17, -13, 13, 6, 14, body_color, place)
    mesh.box(-13, 2, -10, 10, 14, 19, "#477b61", place)
    mesh.box(-8, -3, -4, 4, 19, 22, "#28383b", place)
    mesh.box(4, 12, -9, 2, 14, 18, "#745d43", place)
    mesh.box(15, 20, -7, 7, 10, 17, "#23383d", place)
    for y in (-4, 4):
        mesh.box(20, 21, y - 2, y + 2, 12, 16, "#95c4ca", place)
    add_face_display(mesh, robot.expression, place)
    mesh.box(-13, -8, -9, -5, 19, 23, "#ffc079" if robot.led_on else "#576563", place)
    mesh.box(4, 11, 5, 10, 14, 19, "#91d1c5" if robot.speaker_on else "#3e515c", place)


def add_face_display(mesh, expression, place):
    def screen_point(y, z):
        return place((18 - (z - 17) * 0.78, y, z))

    def screen_rect(left, right, bottom, top):
        return (screen_point(left, bottom), screen_point(right, bottom),
                screen_point(right, top), screen_point(left, top))

    mesh.box(13, 18, -9, 9, 14, 18, SCREEN_EDGE, place)
    color, pixels = face_pixels(expression)
    pitch = 2.15
    details = [(screen_rect(-10.5, 10.5, 17.7, 29.3), SCREEN_COLOR)]
    for column, row in pixels:
        right = FACE_COLUMNS * pitch / 2 - column * pitch
        top = 23.5 + FACE_ROWS * pitch / 2 - row * pitch
        details.append((screen_rect(right - pitch, right, top - pitch, top), color))
    mesh.face(screen_rect(-11.3, 11.3, 17, 30), SCREEN_EDGE, lit=False, details=details)


def add_wheel(mesh, y, phase, place):
    # Alternating tread segments follow the wheel travel from the simulation.
    angles = [tau * (index / 12 + phase / 24) for index in range(12)]
    low, high = [[place((10 * cos(angle), side, 10 + 10 * sin(angle))) for angle in angles]
                 for side in (y - 4, y + 4)]
    mesh.face(low, "#334951")
    mesh.face(high[::-1], "#334951")
    for index in range(12):
        following = (index + 1) % 12
        color = "#647b83" if index % 2 == 0 else "#263941"
        mesh.face((low[index], high[index], high[following], low[following]), color)

    outside = y + (4.3 if y > 0 else -4.3)
    hub = [place((5 * cos(angle), outside, 10 + 5 * sin(angle))) for angle in angles]
    mesh.face(hub[::-1] if y > 0 else hub, "#829da5")
