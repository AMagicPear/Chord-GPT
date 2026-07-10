"""Manim animation: the Tonnetz lattice + I-IV-V-I triangle + key transposition.

Renders a single MP4 (≈ 35 s) that the B-station video can drop directly
into the "Tonnetz encoding" segment of the script.

Scene structure:
  0.0 s – Tonnetz grid fades in (12 major-chord circles, F × C axes)
  4.0 s – C major I-IV-V-I triangle draws itself, animated line
  9.0 s – Voice-leading annotation: "Voice leading = short path"
 13.0 s – Triangle disappears, origin marker slides right
 17.0 s – Same triangle redrawn at D-major origin: "I → IV → V → I again"
 22.0 s – Side-by-side: C-major path vs D-major path, same shape
 27.0 s – Both paths highlighted; final caption: "One shape · 12 keys"
 32.0 s – Fade out

Output:
    experiments/results/tonnetz_animation.mp4  (1080p30, ~35 s)

Render:
    uv run --with manim python experiments/scripts/16_tonnetz_animation.py
    (then render with: manim -qm --format=mp4 ...)
"""
from __future__ import annotations

# Manim is heavy — keep imports tight
from manim import (
    Scene, VGroup, Dot, Circle, Text, Line, Arrow, Axes, MathTex,
    FadeIn, FadeOut, Create, Write, Transform, ReplacementTransform,
    UP, DOWN, LEFT, RIGHT, ORIGIN, BLUE, RED, ORANGE, GREEN, YELLOW,
    WHITE, GREY, BLACK, PI, DEGREES,
    Rectangle, SurroundingRectangle,
    config,
)


# ---- Tonnetz coordinate math (mirrors src/tonnetz.py) -------------------
NUM_FIFTHS = 13
NUM_THIRDS = 5
TONNETZ_FIFTHS_MIN = -6
TONNETZ_THIRDS_MIN = -2


def relative_to_fifths(r: int) -> int:
    return ((r * 7) % 12) - (12 if ((r * 7) % 12) > 6 else 0)


def relative_to_thirds(r: int) -> int:
    return (r % 3) - 1


def cell_pos(f: int, c: int) -> tuple[float, float]:
    """Map (F, C) coordinates to scene (x, y) with a generous cell size."""
    cell = 0.85
    return ((f - TONNETZ_FIFTHS_MIN) * cell - 6 * cell,
            (c - TONNETZ_THIRDS_MIN) * cell - 2 * cell)


PC_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def chord_xy(relative_root: int) -> tuple[float, float]:
    """XY position on the scene for a major-quality chord of given relative root."""
    f = relative_to_fifths(relative_root)
    c = relative_to_thirds(relative_root)
    return cell_pos(f, c)


def p3(xy: tuple[float, float]) -> list[float]:
    """Convert a 2-tuple to a 3D point (z=0) for Manim primitives."""
    return [xy[0], xy[1], 0.0]


# ---- Scene ----------------------------------------------------------------
class TonnetzScene(Scene):
    def construct(self) -> None:
        # ----- Background grid -----------------------------------------------
        # We use a VGroup of Lines to draw the lattice explicitly so the
        # animation reveals cell-by-cell.
        cell = 0.85
        grid = VGroup()
        # vertical lines (F axis)
        for f in range(NUM_FIFTHS):
            x = (f - TONNETZ_FIFTHS_MIN) * cell - 6 * cell
            line = Line(
                start=[x, -3 * cell, 0],
                end=[x,  2 * cell, 0],
                stroke_color=GREY,
                stroke_width=1.0,
                stroke_opacity=0.55,
            )
            grid.add(line)
        # horizontal lines (C axis)
        for c in range(NUM_THIRDS):
            y = (c - TONNETZ_THIRDS_MIN) * cell - 2 * cell
            line = Line(
                start=[-7 * cell, y, 0],
                end=[ 6 * cell, y, 0],
                stroke_color=GREY,
                stroke_width=1.0,
                stroke_opacity=0.55,
            )
            grid.add(line)
        # axis tick labels
        tick_labels = VGroup()
        for f in range(NUM_FIFTHS):
            x = (f - TONNETZ_FIFTHS_MIN) * cell - 6 * cell
            tick_labels.add(Text(str(TONNETZ_FIFTHS_MIN + f),
                                 font_size=16, color=GREY)
                            .move_to([x, -3.0 * cell - 0.30, 0]))
        for c in range(NUM_THIRDS):
            y = (c - TONNETZ_THIRDS_MIN) * cell - 2 * cell
            tick_labels.add(Text(str(TONNETZ_THIRDS_MIN + c),
                                 font_size=16, color=GREY)
                            .move_to([-7 * cell - 0.35, y, 0]))

        axis_labels = VGroup(
            Text("F  (fifths)", font_size=22, color=WHITE)
                .move_to([0, -3.0 * cell - 0.85, 0]),
            Text("C  (major thirds)", font_size=22, color=WHITE)
                .rotate(PI / 2).move_to([-7 * cell - 1.10, 0, 0]),
        )

        # ----- 12 major-chord dots (stagger in) -----------------------------
        dots = VGroup()
        labels = VGroup()
        chords_in_order = sorted(range(12),
                                 key=lambda r: relative_to_fifths(r))
        # group by F so they reveal row-by-row along the F axis
        for f in range(TONNETZ_FIFTHS_MIN, TONNETZ_FIFTHS_MIN + NUM_FIFTHS):
            for r in range(12):
                if relative_to_fifths(r) != f:
                    continue
                x, y = chord_xy(r)
                dot = Dot(point=[x, y, 0], radius=0.22,
                          color=BLUE, fill_opacity=0.9)
                dots.add(dot)
                lbl = Text(PC_NAMES[r], font_size=18,
                           color=WHITE, weight="BOLD")
                lbl.move_to([x, y, 0])
                labels.add(lbl)

        # ----- Caption (title) ----------------------------------------------
        title = Text("Tonnetz lattice for Chord-GPT",
                     font_size=32, color=WHITE, weight="BOLD")
        title.to_edge(UP, buff=0.6)
        subtitle = Text("12 major chords · each row = a fifth, each column = a major third",
                        font_size=18, color=GREY)
        subtitle.next_to(title, DOWN, buff=0.18)

        # ====================================================================
        #  Animation timeline
        # ====================================================================

        # 0. Title + grid + axis labels appear (0–3 s)
        self.play(FadeIn(title), FadeIn(subtitle), run_time=1.0)
        self.play(Create(grid), FadeIn(tick_labels), FadeIn(axis_labels),
                  run_time=1.5)

        # Chord dots stagger in along F axis (3–7 s)
        self.play(FadeIn(dots, lag_ratio=0.15), run_time=2.5)
        self.play(FadeIn(labels), run_time=1.0)
        self.wait(0.5)

        # ----- I-IV-V-I triangle for C major -------------------------------
        # Relative roots: I=C (0), IV=F (5), V=G (7)
        tri_points = [chord_xy(0), chord_xy(5), chord_xy(7)]
        tri_lines = VGroup(
            Line(p3(tri_points[0]), p3(tri_points[1]),
                 color=ORANGE, stroke_width=8),
            Line(p3(tri_points[1]), p3(tri_points[2]),
                 color=ORANGE, stroke_width=8),
            Line(p3(tri_points[2]), p3(tri_points[0]),
                 color=ORANGE, stroke_width=8),
        )

        # Function labels (I, IV, V) with chords
        fn_labels = VGroup(
            Text("I  (C)", font_size=22, color=ORANGE, weight="BOLD")
                .move_to([tri_points[0][0], tri_points[0][1] - 0.85, 0]),
            Text("IV (F)", font_size=22, color=ORANGE, weight="BOLD")
                .move_to([tri_points[1][0] - 0.95, tri_points[1][1] + 0.55, 0]),
            Text("V  (G)", font_size=22, color=ORANGE, weight="BOLD")
                .move_to([tri_points[2][0] + 0.95, tri_points[2][1] - 0.55, 0]),
        )

        # 7–10 s: triangle draws itself, function labels appear
        self.play(Create(tri_lines[0]), run_time=0.8)
        self.play(Create(tri_lines[1]), run_time=0.8)
        self.play(Create(tri_lines[2]), run_time=0.8)
        self.play(Write(fn_labels), run_time=1.0)
        self.wait(0.5)

        # 10–13 s: voice-leading annotation
        vleading = Text("Voice leading = shortest path on the grid",
                        font_size=24, color=ORANGE, weight="BOLD")
        vleading.to_edge(DOWN, buff=0.9)
        self.play(Write(vleading), run_time=1.5)
        self.wait(1.5)

        # ----- Key transposition demo ---------------------------------------
        # Remove triangle + labels, add a glowing origin marker
        origin_c = Dot(point=[0, 0, 0], radius=0.32,
                       color=YELLOW, fill_opacity=1.0)
        origin_label_c = Text("C", font_size=20, color=BLACK, weight="BOLD")
        origin_label_c.move_to([0, 0, 0])
        origin_caption = Text("key = C major",
                              font_size=18, color=YELLOW)
        origin_caption.to_edge(DOWN, buff=0.55)

        self.play(FadeOut(tri_lines), FadeOut(fn_labels),
                  FadeOut(vleading),
                  FadeIn(origin_c), FadeIn(origin_label_c),
                  Write(origin_caption),
                  run_time=1.2)
        self.wait(0.5)

        # Slide origin right by 1 cell (= up a fifth = D major)
        # D's tonic is +7 semitones from C, so origin moves +1 on F axis
        origin_d = Dot(point=[cell, 0, 0], radius=0.32,
                       color=YELLOW, fill_opacity=1.0)
        origin_label_d = Text("D", font_size=20, color=BLACK, weight="BOLD")
        origin_label_d.move_to([cell, 0, 0])
        new_caption = Text("key = D major",
                           font_size=18, color=YELLOW)
        new_caption.next_to(vleading, UP, buff=0.18)

        # I-IV-V in D major = D, G, A → relative roots = 0, 5, 9
        # but since we're "translating" the lattice, we draw the SAME triangle
        # at offset (+1, 0) — that's the visual punchline.
        tri_points_d = [chord_xy(0)[0] + cell, chord_xy(5)[0] + cell, chord_xy(7)[0] + cell], [chord_xy(0)[1], chord_xy(5)[1], chord_xy(7)[1]]
        # simpler: use chord_xy with the same relative roots but shift x
        d_off = cell
        tri_d = [
            (chord_xy(0)[0] + d_off, chord_xy(0)[1]),
            (chord_xy(5)[0] + d_off, chord_xy(5)[1]),
            (chord_xy(7)[0] + d_off, chord_xy(7)[1]),
        ]
        tri_lines_d = VGroup(
            Line(p3(tri_d[0]), p3(tri_d[1]), color=GREEN, stroke_width=8),
            Line(p3(tri_d[1]), p3(tri_d[2]), color=GREEN, stroke_width=8),
            Line(p3(tri_d[2]), p3(tri_d[0]), color=GREEN, stroke_width=8),
        )
        fn_labels_d = VGroup(
            Text("I  (D)", font_size=22, color=GREEN, weight="BOLD")
                .move_to([tri_d[0][0], tri_d[0][1] - 0.85, 0]),
            Text("IV (G)", font_size=22, color=GREEN, weight="BOLD")
                .move_to([tri_d[1][0] - 0.95, tri_d[1][1] + 0.55, 0]),
            Text("V  (A)", font_size=22, color=GREEN, weight="BOLD")
                .move_to([tri_d[2][0] + 0.95, tri_d[2][1] - 0.55, 0]),
        )

        # Slide the origin
        self.play(Transform(origin_c, origin_d),
                  Transform(origin_label_c, origin_label_d),
                  Transform(origin_caption, new_caption),
                  run_time=1.5)
        self.wait(0.4)
        # Draw the same triangle shape in D
        self.play(Create(tri_lines_d[0]), run_time=0.6)
        self.play(Create(tri_lines_d[1]), run_time=0.6)
        self.play(Create(tri_lines_d[2]), run_time=0.6)
        self.play(Write(fn_labels_d), run_time=1.0)
        self.wait(0.6)

        # Final caption: same shape, different key
        conclusion = Text("Same triangle · 12 keys",
                          font_size=26, color=WHITE, weight="BOLD")
        conclusion.next_to(new_caption, UP, buff=0.20)
        self.play(FadeOut(origin_caption),
                  Write(conclusion),
                  run_time=1.4)
        self.wait(2.5)

        # Fade out
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.5)