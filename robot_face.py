"""Pixel expressions shared by the two renderers and the robot cutaway."""

import pygame


FACE_COLUMNS = 9
FACE_ROWS = 5
SCREEN_COLOR = "#10252b"
SCREEN_EDGE = "#537781"

FACES = {
    "Idle": ("#8dedc7", ("..#...#..", "..#...#..", ".........", "..#...#..", "...###...")),
    "Driving": ("#8dedc7", (".##...##.", "..#...#..", ".........", "...###...", ".........")),
    "Reversing": ("#9ec9ff", ("..#...#..", ".###.###.", ".........", "..#####..", ".........")),
    "Turning left": ("#9ec9ff", (".#...#...", ".#...#...", ".........", "..####...", ".........")),
    "Turning right": ("#9ec9ff", ("...#...#.", "...#...#.", ".........", "...####..", ".........")),
    "Blocked": ("#ffba79", (".###.###.", ".#.#.#.#.", ".........", "....#....", "...#.#...")),
    "Happy": ("#ffe18e", ("..#...#..", ".#.#.#.#.", ".........", "..#####..", "...###...")),
    "Firing": ("#ffe18e", (".#.....#.", "..#...#..", ".........", "..#####..", "..#...#..")),
    "Tagged": ("#ff9c9f", (".#.#.#.#.", "..#...#..", ".#.#.#.#.", ".........", "...###...")),
    "Winner": ("#ffe18e", (".#.....#.", "###...###", ".#.....#.", "..#####..", "...###...")),
    "Lost": ("#ff9c9f", ("..#...#..", ".#.....#.", ".........", "...###...", "..#...#..")),
}


def face_pixels(expression):
    color, rows = FACES[expression]
    pixels = ((column, row) for row, line in enumerate(rows) for column, pixel in enumerate(line)
              if pixel == "#")
    return color, pixels


def draw_face(surface, rect, expression):
    pygame.draw.rect(surface, SCREEN_COLOR, rect, border_radius=4)
    pygame.draw.rect(surface, SCREEN_EDGE, rect, width=1, border_radius=4)
    size = min((rect.width - 4) // FACE_COLUMNS, (rect.height - 4) // FACE_ROWS)
    x = rect.centerx - FACE_COLUMNS * size // 2
    y = rect.centery - FACE_ROWS * size // 2
    color, pixels = face_pixels(expression)
    for column, row in pixels:
        pygame.draw.rect(surface, color, (x + column * size, y + row * size, size, size))
