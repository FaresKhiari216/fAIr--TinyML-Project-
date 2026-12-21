import argparse
from array import array
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from math import pi, radians, sin
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import pygame

from arena_3d import View3D
from gesture_input import CameraReading, Decision, GESTURES, MOTION, PREVIEW_SIZE
from arduino_gesture_input import ArduinoGestureCamera
from arduino_link import make_link
from robot_face import draw_face
from voice_input import LABELS as VOICE_LABELS, VoiceListener


WINDOW = (920, 828)
ARENA = pygame.Rect(24, 104, 872, 470)
OBSTACLES = (
    pygame.Rect(268, 209, 86, 168),
    pygame.Rect(447, 171, 183, 58),
    pygame.Rect(502, 368, 72, 131),
    pygame.Rect(690, 293, 124, 66),
)
SPAWN = (124, 294)
SECOND_SPAWN = (794, 459)
RADIUS = 23
DRIVE_SPEED = 165  # pixels per second
TURN_SPEED = 150  # degrees per second
HALF_TRACK = 17  # pixels from the center to each wheel
SENSOR_RANGE = 180  # pixels from the front bumper
BEEP_DURATION = 1 / 7

BACKGROUND = "#10191e"
FLOOR = "#16252b"
GRID = "#20333a"
BORDER = "#405a62"
FOREGROUND = "#e9f2ee"
MUTED = "#a6bdbe"
MINT = "#8dedc7"
AMBER = "#ffba79"
PLAYER_TWO = "#ffb385"
WIN_SCORE = 5
PULSE_SPEED = 440
PULSE_RADIUS = 4
SHOT_COOLDOWN = 0.45
CAMERA_PANEL = pygame.Rect(WINDOW[0], ARENA.top, 276, ARENA.height)
CAMERA_PREVIEW = pygame.Rect(CAMERA_PANEL.x + 13, CAMERA_PANEL.y + 50, *PREVIEW_SIZE)
CAMERA_SWITCH = pygame.Rect(CAMERA_PANEL.right - 121, CAMERA_PANEL.y + 10, 108, 30)
PHONE_FIELD = pygame.Rect(CAMERA_PREVIEW.x + 10, CAMERA_PREVIEW.y + 46, 230, 32)
PHONE_CONNECT = pygame.Rect(PHONE_FIELD.x, PHONE_FIELD.bottom + 14, 92, 31)


LINK = None   # the Arduino (or its Python twin); set in __main__ before main() runs


def GestureCamera(source):
    """Same name and call as before, but the decision now comes from the Arduino."""
    return ArduinoGestureCamera(source, LINK)


def valid_stream_url(value):
    if any(character.isspace() for character in value):
        return False
    try:
        url = urlsplit(value)
        return url.scheme in {"http", "https", "rtsp", "rtsps"} and bool(url.hostname)
    except ValueError:
        return False


class CameraControls:
    def __init__(self, source, webcam_index):
        self.source = source
        self.webcam_index = webcam_index
        self.phone_url = source if isinstance(source, str) else None
        self.draft = ""
        self.editing = False
        self.error = ""

    def handle_event(self, event, display_size, scene_size):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            x, y = (int(position * logical / physical) for position, logical, physical
                    in zip(event.pos, scene_size, display_size))
            if CAMERA_SWITCH.collidepoint(x, y):
                self.toggle()
                return True
            if self.editing and PHONE_CONNECT.collidepoint(x, y):
                self.connect_phone()
                return True

        if self.editing:
            if event.type == pygame.TEXTINPUT:
                self.draft = (self.draft + event.text)[:2048]
                self.error = ""
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.end_edit()
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.connect_phone()
                elif event.key == pygame.K_BACKSPACE:
                    self.draft = self.draft[:-1]
                    self.error = ""
                elif event.key == pygame.K_v and event.mod & (pygame.KMOD_CTRL | pygame.KMOD_GUI):
                    try:
                        if not pygame.scrap.get_init():
                            pygame.scrap.init()
                        data = pygame.scrap.get("text/plain;charset=utf-8") or pygame.scrap.get(pygame.SCRAP_TEXT)
                        if data:
                            self.draft = data.rstrip(b"\x00").decode("utf-8", errors="replace").strip()[:2048]
                            self.error = ""
                    except pygame.error:
                        self.error = "Type the stream URL to continue."
            return True

        if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
            self.toggle()
            return True
        return False

    def toggle(self):
        if self.editing:
            self.end_edit()
        elif isinstance(self.source, str):
            self.source = self.webcam_index
        elif self.phone_url:
            self.source = self.phone_url
        else:
            self.editing = True
            pygame.key.start_text_input()

    def end_edit(self):
        self.editing = False
        self.error = ""
        pygame.key.stop_text_input()

    def connect_phone(self):
        url = self.draft.strip()
        if not valid_stream_url(url):
            self.error = "Enter an HTTP or RTSP stream URL."
            return
        self.phone_url = self.source = url
        self.end_edit()


def can_occupy(position):
    """Check the circular footprint against the arena and obstacles."""
    x, y = position
    if not (ARENA.left + RADIUS <= x <= ARENA.right - RADIUS
            and ARENA.top + RADIUS <= y <= ARENA.bottom - RADIUS):
        return False

    for obstacle in OBSTACLES:
        closest_x = max(obstacle.left, min(x, obstacle.right))
        closest_y = max(obstacle.top, min(y, obstacle.bottom))
        if (x - closest_x) ** 2 + (y - closest_y) ** 2 < RADIUS ** 2:
            return False
    return True


@dataclass
class Robot:
    position: pygame.Vector2 = field(default_factory=lambda: pygame.Vector2(SPAWN))
    heading: float = 0.0
    blocked: bool = False
    led_on: bool = False
    speaker_on: bool = False
    speaker_available: bool = True
    left_speed: float = 0.0
    right_speed: float = 0.0
    left_tread: float = 0.0
    right_tread: float = 0.0
    reaction: str = ""
    reaction_time: float = 0.0

    @property
    def forward(self):
        return pygame.Vector2(1, 0).rotate(self.heading)

    @property
    def expression(self):
        if self.reaction_time > 0:
            return self.reaction
        if self.blocked:
            return "Blocked"
        if self.led_on or self.speaker_on:
            return "Happy"
        if self.left_speed != self.right_speed:
            return "Turning right" if self.left_speed > self.right_speed else "Turning left"
        if self.left_speed:
            return "Driving" if self.left_speed > 0 else "Reversing"
        return "Idle"

    def react(self, expression, seconds):
        self.reaction = expression
        self.reaction_time = seconds

    def update(self, drive, turn, dt, other=None):
        self.reaction_time = max(0, self.reaction_time - dt)
        # Screen Y increases downward, so positive headings turn clockwise.
        middle_heading = self.heading + turn * TURN_SPEED * dt / 2
        self.heading = (self.heading + turn * TURN_SPEED * dt) % 360
        movement = pygame.Vector2(drive * DRIVE_SPEED * dt, 0).rotate(middle_heading)
        candidate = self.position + movement
        overlaps = other is not None and candidate.distance_squared_to(other.position) < (2 * RADIUS) ** 2
        self.blocked = bool(drive) and (not can_occupy(candidate) or overlaps)
        if not self.blocked:
            self.position = candidate

        # Wheel velocity is center velocity plus or minus yaw rate times half the track.
        center_speed = 0 if self.blocked else drive * DRIVE_SPEED
        spin_speed = radians(turn * TURN_SPEED) * HALF_TRACK
        self.left_speed = center_speed + spin_speed
        self.right_speed = center_speed - spin_speed
        self.left_tread = (self.left_tread + self.left_speed * dt) % 12
        self.right_tread = (self.right_tread + self.right_speed * dt) % 12

    def sense(self):
        """Return the beam endpoints and the first blocked distance in pixels."""
        direction = self.forward
        origin = self.position + direction * RADIUS
        for distance in range(SENSOR_RANGE + 1):
            point = origin + direction * distance
            if not ARENA.collidepoint(point) or any(
                obstacle.collidepoint(point) for obstacle in OBSTACLES
            ):
                return origin, point, distance
        return origin, origin + direction * SENSOR_RANGE, None


@dataclass
class Pulse:
    owner: int
    position: pygame.Vector2
    direction: pygame.Vector2
    remaining: float = 1.4


class Match:
    def __init__(self):
        self.robots = [Robot(), Robot(pygame.Vector2(SECOND_SPAWN), 180)]
        self.score = [0, 0]
        self.pulses = []
        self.ready_at = [0.0, 0.0]
        self.winner = None
        self.fist_latched = False
        self.release_started = None
        self.gesture_flash_until = 0.0

    def fist_pressed(self, reading, now):
        if reading is None or not reading.preview:
            self.release_started = None
            return False
        if reading.decision.gesture == "Closed_Fist":
            self.release_started = None
            if reading.decision.fist_ready and not self.fist_latched:
                self.fist_latched = True
                return True
        elif self.release_started is None:
            self.release_started = now
        elif now - self.release_started >= 0.18:
            self.fist_latched = False
        return False

    def fire(self, player, now):
        if self.winner is not None or now < self.ready_at[player]:
            return False
        robot = self.robots[player]
        robot.react("Firing", 0.28)
        self.pulses.append(Pulse(player, robot.position.copy(), robot.forward))
        self.ready_at[player] = now + SHOT_COOLDOWN
        return True

    def advance(self, dt, now):
        if self.winner is not None:
            return
        active = []
        hits = set()
        for pulse in self.pulses:
            step = min(dt, pulse.remaining)
            start = pulse.position
            end = start + pulse.direction * PULSE_SPEED * step
            reach = PULSE_SPEED * step
            blocked = False
            for wall in OBSTACLES:
                crossing = wall.inflate(2 * PULSE_RADIUS, 2 * PULSE_RADIUS).clipline(start, end)
                if crossing:
                    reach = min(reach, start.distance_to(crossing[0]))
                    blocked = True
            target = self.robots[1 - pulse.owner].position - start
            along = target.dot(pulse.direction)
            nearest = pulse.direction * max(0, min(along, reach))
            if target.distance_squared_to(nearest) <= (RADIUS + PULSE_RADIUS) ** 2:
                hits.add(pulse.owner)
            elif not blocked and ARENA.collidepoint(end) and pulse.remaining > dt:
                pulse.position = end
                pulse.remaining -= dt
                active.append(pulse)
        self.pulses = active
        if not hits:
            return
        self.robots = [Robot(), Robot(pygame.Vector2(SECOND_SPAWN), 180)]
        if len(hits) == 1:
            player = hits.pop()
            self.score[player] += 1
            if self.score[player] == WIN_SCORE:
                self.winner = player
                self.robots[player].react("Winner", float("inf"))
                self.robots[1 - player].react("Lost", float("inf"))
            else:
                self.robots[player].react("Happy", 0.65)
                self.robots[1 - player].react("Tagged", 0.65)
        else:
            for robot in self.robots:
                robot.react("Tagged", 0.65)
        self.pulses.clear()
        self.ready_at = [now + SHOT_COOLDOWN] * 2


def make_course():
    surface = pygame.Surface(WINDOW)
    surface.fill(BACKGROUND)
    pygame.draw.rect(surface, FLOOR, ARENA)
    for x in range(ARENA.left + 24, ARENA.right, 24):
        pygame.draw.line(surface, GRID, (x, ARENA.top), (x, ARENA.bottom - 1))
    for y in range(ARENA.top + 24, ARENA.bottom, 24):
        pygame.draw.line(surface, GRID, (ARENA.left, y), (ARENA.right - 1, y))
    pygame.draw.rect(surface, BORDER, ARENA, width=2)
    for obstacle in OBSTACLES:
        pygame.draw.rect(surface, "#32474f", obstacle, border_radius=6)
        pygame.draw.rect(surface, "#607a82", obstacle, width=2, border_radius=6)
    return surface


def draw_robot(surface, robot, color=MINT):
    def polygon(color, points):
        rotated = [robot.position + pygame.Vector2(point).rotate(robot.heading)
                   for point in points]
        pygame.draw.polygon(surface, color, rotated)

    pygame.draw.circle(surface, "#0d181d", robot.position, RADIUS)
    for y in (-HALF_TRACK, HALF_TRACK):
        polygon("#536b73", [(-11, y - 4), (10, y - 4), (10, y + 4), (-11, y + 4)])
    pygame.draw.circle(surface, color, robot.position, 16)
    pygame.draw.circle(surface, color, robot.position + robot.forward * 20, 3)
    if robot.led_on:
        pygame.draw.circle(surface, AMBER, robot.position - robot.forward * 10, 5)
    screen_rect = pygame.Rect(0, 0, 25, 15)
    screen_rect.center = robot.position
    draw_face(surface, screen_rect, robot.expression)


def draw_top_down(screen, robots, pulses, beam):
    origin, end, distance, beam_color = beam
    pygame.draw.aaline(screen, beam_color, origin, end)
    if distance is not None:
        pygame.draw.circle(screen, beam_color, end, 4)
    for robot, color in robots:
        draw_robot(screen, robot, color)
    for pulse, color in pulses:
        pygame.draw.line(screen, color, pulse.position - pulse.direction * 12, pulse.position, 2)
        pygame.draw.circle(screen, color, pulse.position, PULSE_RADIUS)
    return [(robot.position.x, robot.position.y - RADIUS - 3) for robot, _ in robots]


def draw_frame(screen, course, robot, fonts, match=None, view=None, voice_status=None):
    heading_font, label_font, value_font = fonts
    screen.blit(course, (0, 0))

    origin, end, distance = robot.sense()
    beam_color = AMBER if distance is not None else "#4d9e88"
    beam = (origin, end, distance, beam_color)
    robots = [(robot, MINT)] if match is None else [(robot, MINT), (match.robots[1], PLAYER_TWO)]
    pulses = [] if match is None else [(pulse, (MINT, PLAYER_TWO)[pulse.owner]) for pulse in match.pulses]
    if view is None:
        anchors = draw_top_down(screen, robots, pulses, beam)
    else:
        anchors = view.draw(screen, OBSTACLES, robots, pulses, beam)
    if match is not None:
        for index, anchor in enumerate(anchors):
            marker = label_font.render(f"P{index + 1}", True, (MINT, PLAYER_TWO)[index], BACKGROUND)
            screen.blit(marker, marker.get_rect(midbottom=anchor))
        if match.winner is not None:
            banner = pygame.Rect(0, 0, 290, 90)
            banner.center = ARENA.center
            pygame.draw.rect(screen, BACKGROUND, banner, border_radius=8)
            pygame.draw.rect(screen, BORDER, banner, width=1, border_radius=8)
            result = heading_font.render(f"Player {match.winner + 1} wins", True, (MINT, PLAYER_TWO)[match.winner])
            screen.blit(result, result.get_rect(center=(banner.centerx, banner.top + 32)))
            help_text = label_font.render("R  Rematch     V  Solo mode", True, MUTED)
            screen.blit(help_text, help_text.get_rect(center=(banner.centerx, banner.top + 66)))

    title = "fAIr 1v1" if match is not None else "fAIr robot simulator"
    screen.blit(heading_font.render(title, True, FOREGROUND), (24, 29))
    readings = (
        (480, "HEADING", f"{round(robot.heading) % 360:03d}°", FOREGROUND),
        (600, "FRONT RANGE", f"{distance} px" if distance is not None
         else f"> {SENSOR_RANGE} px", beam_color if distance is not None else MINT),
        (755, "DRIVE STATUS", "Blocked" if robot.blocked else "Clear",
         AMBER if robot.blocked else MINT),
    )
    if match is not None:
        readings = (
            (218, "PLAYER 1", str(match.score[0]), MINT),
            (322, "PLAYER 2", str(match.score[1]), PLAYER_TWO),
            (458, "TARGET SCORE", str(WIN_SCORE), FOREGROUND),
            *readings[1:],
        )
    for x, label, value, color in readings:
        screen.blit(label_font.render(label, True, MUTED), (x, 25))
        screen.blit(value_font.render(value, True, color), (x, 48))

    view_controls = "Q / E  Orbit     Tab  2D view" if view is not None else "Tab  3D view"
    hint = label_font.render(view_controls, True, MUTED)
    screen.blit(hint, hint.get_rect(topright=(ARENA.right, 81)))
    if voice_status is not None:
        text, active = voice_status
        screen.blit(label_font.render(f"Voice  {text}", True, MINT if active else MUTED), (24, 81))

    if match is None:
        controls = "Arrows / WASD  Drive     V  1v1 mode     B  LED and beep     R  Reset     Esc  Quit"
    else:
        controls = "P1  Gestures / WASD · Fist / Space fire     P2  Arrows · Enter fire     R  Reset     V  Solo"
    screen.blit(label_font.render(controls, True, MUTED), (24, 796))
    return distance


def draw_robot_parts(screen, robot, distance, source, fonts, versus=False):
    _, label_font, value_font = fonts

    def label(text, x, y, color=FOREGROUND, font=label_font):
        screen.blit(font.render(text, True, color), (x, y))

    def board(rect, name, color):
        pygame.draw.rect(screen, BACKGROUND, rect, border_radius=5)
        pygame.draw.rect(screen, color, rect, width=1, border_radius=5)
        text = label_font.render(name, True, color)
        screen.blit(text, text.get_rect(center=rect.center))

    panel = pygame.Rect(24, 590, screen.get_width() - 48, 186)
    pygame.draw.rect(screen, FLOOR, panel, border_radius=8)
    pygame.draw.rect(screen, BORDER, panel, width=1, border_radius=8)
    label("P1 robot cutaway" if versus else "Robot cutaway", 42, 605, font=value_font)

    # Top view with the nose on the right and the left wheel above the chassis.
    chassis = [(208, 647), (427, 647), (477, 675), (477, 721), (427, 749), (208, 749)]
    pygame.draw.polygon(screen, "#23383d", chassis)
    pygame.draw.aalines(screen, BORDER, True, chassis)
    wire_color = MINT if robot.left_speed or robot.right_speed else BORDER
    pygame.draw.lines(screen, wire_color, False, [(422, 698), (429, 698), (429, 655), (309, 655)], 2)
    pygame.draw.lines(screen, wire_color, False, [(429, 698), (429, 742), (309, 742)], 2)
    pygame.draw.line(screen, wire_color, (322, 698), (334, 698), 2)
    board(pygame.Rect(216, 682, 106, 32), "Raspberry Pi 4", MINT)
    board(pygame.Rect(334, 682, 94, 32), "Motor driver", MINT if robot.left_speed or robot.right_speed else MUTED)

    for name, y, speed, tread in (
        ("Left wheel", 655, robot.left_speed, robot.left_tread),
        ("Right wheel", 742, robot.right_speed, robot.right_tread),
    ):
        wheel = pygame.Rect(169, y - 11, 72, 22)
        pygame.draw.line(screen, BORDER, (133, y), (wheel.left, y))
        pygame.draw.line(screen, wire_color, (wheel.right, y), (263, y), 2)
        pygame.draw.rect(screen, BACKGROUND, wheel, border_radius=4)
        pygame.draw.rect(screen, BORDER, wheel, width=1, border_radius=4)
        for x in range(0, wheel.width - 12, 12):
            tread_x = wheel.left + 4 + x + round(tread)
            pygame.draw.line(screen, MINT if speed else BORDER,
                             (tread_x, wheel.top + 4), (tread_x, wheel.bottom - 5), 2)
        board(pygame.Rect(263, y - 11, 58, 22), "Motor", MINT if speed else MUTED)
        label(name, 42, y - 16)
        direction = "Forward" if speed > 0 else "Reverse" if speed < 0 else "Stopped"
        label(direction, 42, y + 2, MINT if speed else MUTED)

    led_color = AMBER if robot.led_on else BORDER
    speaker_color = MINT if robot.speaker_on else MUTED
    sensor_color = AMBER if distance is not None else MINT
    pygame.draw.circle(screen, led_color, (443, 680), 6)
    pygame.draw.circle(screen, speaker_color, (443, 716), 7, width=2)
    pygame.draw.rect(screen, sensor_color, (472, 691, 10, 14), border_radius=3)
    pygame.draw.line(screen, BORDER, (482, 698), (508, 698))

    pygame.draw.line(screen, BORDER, (523, 608), (523, 758))
    input_name = "Phone camera" if isinstance(source, str) else (
        "Webcam" if isinstance(source, int) else "Keyboard"
    )
    x = 542
    for index, name in enumerate((input_name, "Raspberry Pi 4", "Driver", "Motors")):
        if index:
            pygame.draw.line(screen, MINT, (x, 622), (x + 10, 622))
            pygame.draw.lines(screen, MINT, False, [(x + 6, 618), (x + 10, 622), (x + 6, 626)])
            x += 14
        label(name, x, 615, MINT)
        x += label_font.size(name)[0] + 5
    pygame.draw.rect(screen, sensor_color, (542, 647, 9, 12), border_radius=3)
    label("Front sensor", 564, 646)
    label(f"{distance} px" if distance is not None else f"> {SENSOR_RANGE} px", 692, 646, MUTED)
    pygame.draw.circle(screen, led_color, (547, 678), 5)
    label("LED", 564, 671)
    label("On" if robot.led_on else "Off", 692, 671, AMBER if robot.led_on else MUTED)
    pygame.draw.circle(screen, speaker_color, (547, 703), 6, width=2)
    label("Speaker", 564, 696)
    speaker_status = "Beeping" if robot.speaker_on else "Idle" if robot.speaker_available else "Unavailable"
    label(speaker_status, 692, 696, MINT if robot.speaker_on else MUTED)
    face_rect = pygame.Rect(778, 644, 99, 51)
    draw_face(screen, face_rect, robot.expression)
    face_label = label_font.render(robot.expression, True, FOREGROUND)
    screen.blit(face_label, face_label.get_rect(midtop=(face_rect.centerx, face_rect.bottom + 4)))
    label("Opposite wheel directions turn in place.", 542, 722, MUTED)
    label("Press B to test the LED and speaker", 542, 746, MUTED)


def draw_gesture_panel(screen, reading, keyboard_override, latency_ms, fonts, controls, versus=False,
                       fired=False, voice_action=None):
    _, label_font, value_font = fonts
    panel, preview = CAMERA_PANEL, CAMERA_PREVIEW

    def button(rect, label):
        pygame.draw.rect(screen, "#23383d", rect, border_radius=5)
        pygame.draw.rect(screen, MINT, rect, width=1, border_radius=5)
        text = label_font.render(label, True, MINT)
        screen.blit(text, text.get_rect(center=rect.center))

    pygame.draw.rect(screen, FLOOR, panel, border_radius=8)
    pygame.draw.rect(screen, BORDER, panel, width=1, border_radius=8)
    decision = reading.decision
    phone_active = isinstance(controls.source, str)
    title = "Phone camera" if phone_active else "PC camera"
    screen.blit(value_font.render(title, True, FOREGROUND), (preview.x, panel.y + 15))
    switch_label = "Cancel (Esc)" if controls.editing else "Use PC (C)" if phone_active else "Use phone (C)"
    button(CAMERA_SWITCH, switch_label)
    pygame.draw.rect(screen, BACKGROUND, preview)
    if controls.editing:
        title = label_font.render("Phone video URL", True, FOREGROUND)
        screen.blit(title, (PHONE_FIELD.x, preview.y + 18))
        pygame.draw.rect(screen, FLOOR, PHONE_FIELD, border_radius=4)
        pygame.draw.rect(screen, AMBER if controls.error else MINT, PHONE_FIELD, width=1, border_radius=4)
        field = PHONE_FIELD.inflate(-12, -4)
        value = controls.draft + "|" if controls.draft else "Paste or type the URL"
        entry = label_font.render(value, True, FOREGROUND if controls.draft else MUTED)
        old_clip = screen.get_clip()
        screen.set_clip(field)
        screen.blit(entry, (min(field.x, field.right - entry.get_width()), field.centery - entry.get_height() // 2))
        screen.set_clip(old_clip)
        button(PHONE_CONNECT, "Connect")
        hint = controls.error or "Ctrl+V to paste, Enter to connect"
        screen.blit(label_font.render(hint, True, AMBER if controls.error else MUTED),
                    (PHONE_FIELD.x, PHONE_CONNECT.bottom + 14))
    elif reading.preview:
        image = pygame.image.frombuffer(reading.preview, reading.size, "RGB")
        screen.blit(image, image.get_rect(center=preview.center))
    else:
        message = label_font.render(decision.status, True, MUTED)
        screen.blit(message, message.get_rect(center=preview.center))

    action = "FIRE PULSE" if fired else "Keyboard override" if keyboard_override else decision.action
    if voice_action is not None and not fired:
        action = f"Voice: {VOICE_LABELS[voice_action]}"
    color = MINT if action != "STOP" else AMBER
    screen.blit(value_font.render(action, True, color), (preview.x, preview.bottom + 12))
    score = f"  {decision.confidence:.0%}" if decision.confidence is not None else ""
    result = f"Class {decision.classification}{score}"
    if latency_ms is not None:
        result += f"  /  {latency_ms:.0f} ms"
    screen.blit(label_font.render(result, True, MUTED), (preview.x, preview.bottom + 40))
    if decision.stop_reason and reading.preview:
        screen.blit(label_font.render(decision.status, True, MUTED), (preview.x, preview.bottom + 59))
    elif getattr(reading, "board_us", None) is not None:
        board = f"Arduino {reading.board_us / 1000:.1f} ms  model {reading.model_id}"
        screen.blit(label_font.render(board, True, MUTED), (preview.x, preview.bottom + 59))

    y = preview.bottom + 80
    gesture_rows = (*GESTURES.values(), ("Other / no hand", "AUTRE"))
    if versus:
        gesture_rows += (("Closed fist", "FIRE PULSE"),)
    for sign, action in gesture_rows:
        screen.blit(label_font.render(sign, True, FOREGROUND), (preview.x, y))
        text = label_font.render(action, True, MUTED)
        screen.blit(text, text.get_rect(topright=(preview.right, y)))
        y += 22


def play_button_tone():
    try:
        pygame.mixer.init(frequency=22050, size=-16, channels=1)
        rate, _, channels = pygame.mixer.get_init()
        samples = array("h", (int(5500 * sin(2 * pi * 700 * i / rate))
                              for i in range(round(rate * BEEP_DURATION))))
        if channels == 2:
            samples = array("h", (sample for value in samples for sample in (value, value)))
        return pygame.mixer.Sound(buffer=samples.tobytes()).play() is not None
    except pygame.error:
        return False  # The LED still works on systems without an audio output.


def log_reading(stream, reading, keyboard_override, latency_ms, voice_action=None):
    decision = reading.decision
    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "gesture": decision.gesture,
        "class": decision.classification,
        "confidence": decision.confidence,
        "applied_command": voice_action or ("KEYBOARD" if keyboard_override else decision.action),
        "command_source": "voice" if voice_action else "keyboard" if keyboard_override else "gesture",
        "stop_reason": None if keyboard_override or voice_action else decision.stop_reason,
        "inference_ms": round(reading.inference_ms, 2) if reading.inference_ms is not None else None,
        "image_to_command_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "decision_source": getattr(reading, "source", "mediapipe"),
        "board_inference_us": getattr(reading, "board_us", None),
        "serial_rtt_ms": round(reading.link_ms, 2) if getattr(reading, "link_ms", None) is not None else None,
        "board_model_id": getattr(reading, "model_id", None),
    }
    stream.write(json.dumps(event) + "\n")


def main(source=None, log_path=None, webcam_index=0, versus=False, three_dimensional=False, voice=False):
    pygame.display.init()
    pygame.font.init()
    camera = None
    listener = None
    log = None
    try:
        size = WINDOW if source is None else (WINDOW[0] + 300, WINDOW[1])
        desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
        scale = min(1, (desktop_width - 48) / size[0], (desktop_height - 88) / size[1])
        display = pygame.display.set_mode(tuple(round(dimension * scale) for dimension in size))
        screen = display if display.get_size() == size else pygame.Surface(size)
        screen.fill(BACKGROUND)
        pygame.display.set_caption("Robot simulator + Arduino decision")
        course = make_course()
        fonts = tuple(pygame.font.Font(None, size) for size in (44, 21, 30))
        clock = pygame.time.Clock()
        robot = Robot()
        match = Match() if versus else None
        view = View3D(ARENA)
        last_logged = None
        latency_ms = None
        led_started = None
        speaker_available = True
        voice_cutoff = 0.0
        controls = None
        if source is not None:
            if log_path is not None:
                log = log_path.open("a", encoding="utf-8")
            camera = GestureCamera(source)
            controls = CameraControls(source, webcam_index)
            pygame.key.stop_text_input()
        if voice:
            listener = VoiceListener()

        while True:
            # Cap a late frame so the robot cannot jump across a wall.
            dt = min(clock.tick(60) / 1000, 0.05)
            fire_one = fire_two = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if controls is not None and controls.handle_event(event, display.get_size(), size):
                    continue
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key == pygame.K_r:
                        robot = Robot()
                        voice_cutoff = monotonic()
                        if match is not None:
                            match = Match()
                    if event.key == pygame.K_v:
                        match = Match() if match is None else None
                        robot = Robot()
                        voice_cutoff = monotonic()
                    if event.key == pygame.K_TAB:
                        three_dimensional = not three_dimensional
                    if event.key == pygame.K_SPACE:
                        fire_one = True
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        fire_two = True
                    if event.key == pygame.K_b:
                        speaker_available = play_button_tone()
                        led_started = monotonic()

            switched = controls is not None and source != controls.source
            if switched:
                camera.close(wait=False)
                source = controls.source
                camera = GestureCamera(source)
                last_logged = None

            keys = pygame.key.get_pressed()
            if three_dimensional and not (controls is not None and controls.editing):
                view.orbit(int(keys[pygame.K_e]) - int(keys[pygame.K_q]), dt)
            forward, reverse, left, right = (keys[key] for key in (pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d))
            arrow_up, arrow_down, arrow_left, arrow_right = (
                keys[key] for key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT)
            )
            if match is None:
                forward, reverse = forward or arrow_up, reverse or arrow_down
                left, right = left or arrow_left, right or arrow_right
            else:
                robot = match.robots[0]
            drive = int(forward) - int(reverse)
            turn = int(right) - int(left)
            now = monotonic()
            if led_started is not None:
                elapsed = now - led_started
                robot.led_on = elapsed < 0.9 and int(elapsed * 8) % 2 == 0
                robot.speaker_on = speaker_available and elapsed < BEEP_DURATION
                robot.speaker_available = speaker_available
            keyboard_override = (isinstance(source, int) or match is not None) and any((forward, reverse, left, right))
            reading = camera.latest(now) if camera is not None else None
            if controls is not None and controls.editing:
                reading = CameraReading(Decision("Entering phone URL", stop_reason="camera_setup"))
                keyboard_override = False
            elif switched:
                reading = CameraReading(Decision("Switching camera", stop_reason="camera_switch"))
                keyboard_override = False
            if reading is not None and not keyboard_override:
                drive, turn = MOTION[reading.decision.action]
            applied_voice = None
            voice_status = None
            if listener is not None:
                mic = listener.reading
                if switched or (controls is not None and controls.editing):
                    voice_cutoff = now
                command = mic.active(now, voice_cutoff)
                keyboard_active = keyboard_override or (source is None and any((forward, reverse, left, right)))
                palm_stop = (reading is not None and reading.decision.gesture == "Open_Palm"
                             and reading.decision.classification == "STOP")
                if command and (match is None or match.winner is None) and (
                    command == "STOP" or not (keyboard_active or palm_stop)
                ):
                    applied_voice = command
                    drive, turn = MOTION[command]
                    keyboard_override = False
                voice_status = (VOICE_LABELS[applied_voice] if applied_voice else mic.status,
                                applied_voice is not None)
            if match is None:
                robot.update(drive, turn, dt)
            elif match.winner is None and not (controls is not None and controls.editing):
                opponent = match.robots[1]
                robot.update(drive, turn, dt, opponent)
                opponent.update(int(arrow_up) - int(arrow_down), int(arrow_right) - int(arrow_left), dt, robot)
                gesture_fire = match.fist_pressed(reading, now)
                if fire_one or gesture_fire:
                    if match.fire(0, now) and gesture_fire:
                        match.gesture_flash_until = now + 0.28
                if fire_two:
                    match.fire(1, now)
                match.advance(dt, now)
                robot = match.robots[0]
            applied_at = monotonic()
            distance = draw_frame(screen, course, robot, fonts, match,
                                  view if three_dimensional else None, voice_status)
            draw_robot_parts(screen, robot, distance, source, fonts, match is not None)
            if reading is not None:
                logged = (reading.received_at, reading.decision, keyboard_override, applied_voice)
                if logged != last_logged:
                    latency_ms = ((applied_at - reading.received_at) * 1000
                                  if reading.received_at is not None and not (keyboard_override or applied_voice)
                                  else None)
                    if log is not None:
                        log_reading(log, reading, keyboard_override, latency_ms, applied_voice)
                    last_logged = logged
                fired = match is not None and reading.decision.fist_ready and now < match.gesture_flash_until
                draw_gesture_panel(screen, reading, keyboard_override, latency_ms, fonts, controls,
                                   match is not None, fired, applied_voice)
            if screen is not display:
                pygame.transform.smoothscale(screen, display.get_size(), display)
            pygame.display.flip()
    finally:
        pygame.quit()
        if camera is not None:
            camera.close()
        if listener is not None:
            listener.close()
        if log is not None:
            log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drive a small robot around a course in 2D or 3D.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gestures", action="store_true", help="start on the PC webcam (default)")
    mode.add_argument("--stream", help="start on a phone video URL (HTTP/MJPEG or RTSP)")
    mode.add_argument("--keyboard", action="store_true", help="drive without a camera")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--versus", action="store_true", help="start directly in local 1v1 mode")
    parser.add_argument("--3d", dest="three_dimensional", action="store_true", help="start with the 3D view")
    parser.add_argument("--voice", action="store_true", help="enable offline voice commands from the PC microphone")
    parser.add_argument("--log", type=Path, default=Path("gesture_events_arduino.jsonl"),
                        help="gesture log path (default: gesture_events_arduino.jsonl)")
    parser.add_argument("--port", help="serial port of the Arduino, e.g. COM8")
    parser.add_argument("--emulate", type=Path, help="model_int8.npz: use the Python twin instead of a board")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()
    if not args.keyboard and not (args.port or args.emulate):
        parser.error("gesture mode needs --port COMx (the Arduino) or --emulate reports/model_int8.npz; "
                     "or use --keyboard")
    if args.stream is not None and not valid_stream_url(args.stream):
        parser.error("--stream requires a valid HTTP or RTSP video URL")
    source = None if args.keyboard else (args.stream or args.camera)
    if source is not None:
        LINK = make_link(args.port, args.emulate, args.baud)
    try:
        main(source, args.log, args.camera, args.versus, args.three_dimensional, args.voice)
    finally:
        if LINK is not None:
            LINK.close()
