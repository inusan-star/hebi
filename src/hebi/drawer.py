import json
import math

from PIL import Image, ImageColor, ImageDraw


class BattlesnakeBlackoutDrawer:
    """Battlesnake Blackout drawer."""

    def __init__(self):
        self.bg, self.grid, self.panel, self.txt = "#121212", "#2A2A2A", "#1E1E1E", "#F5F5F5"
        self.cs = 40

    def draw_frame(self, state_json: str) -> Image.Image:
        """Renders a single frame."""
        d = json.loads(state_json)
        b, w, h = d["board"], d["board"]["width"], d["board"]["height"]
        rad = d.get("game", {}).get("ruleset", {}).get("settings", {}).get("viewRadius", 0)

        cell_size = self.cs
        vw = ((w * cell_size + 300) + 15) & ~15
        vh = (max(h * cell_size, len(b["snakes"]) * 125 + 150) + 15) & ~15
        cell_size_y = vh / h

        img = Image.new("RGBA", (vw, vh), self.bg)
        draw = ImageDraw.Draw(img, "RGBA")

        draw_rectangle = draw.rectangle
        grid_color = self.grid

        for x in range(w):
            x_cell = x * cell_size
            x_next_cell = x_cell + cell_size

            for y in range(h):
                y1 = (h - 1 - y) * cell_size_y
                y2 = vh - 1 if y == 0 else (h - y) * cell_size_y
                draw_rectangle([x_cell, y1, x_next_cell, y2], outline=grid_color)

        if rad:
            alive_snakes = [sn for sn in b["snakes"] if not sn.get("elimination") and sn["head"]["x"] != -1]

            for s in alive_snakes:
                fog = Image.new("RGBA", img.size, (0, 0, 0, 0))
                f_draw = ImageDraw.Draw(fog)

                hx, hy, sc = s["head"]["x"], s["head"]["y"], self._c(s)
                fill_color = (*sc, 12)
                outline_color = (*sc, 255)

                for dx in range(-rad, rad + 1):
                    abs_dx = abs(dx)
                    max_dy = rad - abs_dx
                    nx = hx + dx

                    if 0 <= nx < w:
                        nx_cell = nx * cell_size
                        nx_next_cell = nx_cell + cell_size

                        for dy in range(-max_dy, max_dy + 1):
                            ny = hy + dy

                            if 0 <= ny < h:
                                cy = (h - 1 - ny) * cell_size_y
                                f_draw.rectangle([nx_cell, cy, nx_next_cell, cy + cell_size_y], fill=fill_color)

                                if dx == -rad or abs(dx - 1) + abs(dy) > rad or nx == 0:
                                    f_draw.line([(nx_cell, cy), (nx_cell, cy + cell_size_y)], fill=outline_color, width=1)

                                if dx == rad or abs(dx + 1) + abs(dy) > rad or nx == w - 1:
                                    right_line_x = nx_next_cell - 1 if nx == w - 1 else nx_next_cell
                                    f_draw.line([(right_line_x, cy), (right_line_x, cy + cell_size_y)], fill=outline_color, width=1)

                                if dy == -max_dy or abs(dx) + abs(dy - 1) > rad or ny == 0:
                                    bottom_line_y = vh - 1 if ny == 0 else cy + cell_size_y
                                    f_draw.line([(nx_cell, bottom_line_y), (nx_next_cell, bottom_line_y)], fill=outline_color, width=1)

                                if dy == max_dy or abs(dx) + abs(dy + 1) > rad or ny == h - 1:
                                    f_draw.line([(nx_cell, cy), (nx_next_cell, cy)], fill=outline_color, width=1)

                img = Image.alpha_composite(img, fog)

            draw = ImageDraw.Draw(img, "RGBA")

        math_hypot = math.hypot

        for s in b["snakes"]:
            if s.get("elimination"):
                sc = tuple(int(c * 0.25 + 20 * 0.75) for c in self._c(s))
                body = [p for p in s["body"] if p["x"] != -1]

                if body:
                    b_pts = [(p["x"] * cell_size + 20, (h - 1 - p["y"]) * cell_size_y + (cell_size_y / 2)) for p in body]

                    if len(b_pts) > 1:
                        tx, ty = b_pts[-1]
                        ptx, pty = b_pts[-2]
                        parent_dx, parent_dy = tx - ptx, ty - pty

                        if parent_dx == parent_dy == 0:
                            parent_dy = 1

                        dist = math_hypot(parent_dx, parent_dy)
                        ux, uy = parent_dx / dist, parent_dy / dist

                        p1 = (tx - uy * 11.75, ty + ux * 11.75)
                        p2 = (tx + uy * 11.75, ty - ux * 11.75)
                        p3 = (tx + ux * 15, ty + uy * 15)

                        draw.polygon([(p1[0], p1[1]), (p2[0], p2[1]), (p3[0], p3[1])], fill=sc)
                        draw.line(b_pts, fill=sc, width=24, joint="curve")

                    hx, hy = b_pts[0]
                    draw.ellipse([hx - 16, hy - 16, hx + 16, hy + 16], fill=sc)

        for f in b["food"]:
            fx, fy = f["x"] * cell_size, (h - 1 - f["y"]) * cell_size_y
            draw.ellipse(
                [fx + 8, fy + (cell_size_y - (cell_size - 16)) / 2, fx + cell_size - 8, fy + (cell_size_y - (cell_size - 16)) / 2 + cell_size - 16],
                fill="#FF4444",
            )

        for s in b["snakes"]:
            if not s.get("elimination"):
                sc = self._c(s)
                body = [p for p in s["body"] if p["x"] != -1]

                if body:
                    b_pts = [(p["x"] * cell_size + 20, (h - 1 - p["y"]) * cell_size_y + (cell_size_y / 2)) for p in body]

                    if len(b_pts) > 1:
                        tx, ty = b_pts[-1]
                        ptx, pty = b_pts[-2]
                        parent_dx, parent_dy = tx - ptx, ty - pty

                        if parent_dx == parent_dy == 0:
                            parent_dy = 1

                        dist = math_hypot(parent_dx, parent_dy)
                        ux, uy = parent_dx / dist, parent_dy / dist

                        p1 = (tx - uy * 11.75, ty + ux * 11.75)
                        p2 = (tx + uy * 11.75, ty - ux * 11.75)
                        p3 = (tx + ux * 15, ty + uy * 15)

                        draw.polygon([(p1[0], p1[1]), (p2[0], p2[1]), (p3[0], p3[1])], fill=sc)
                        draw.line(b_pts, fill=sc, width=24, joint="curve")

                    hx, hy = b_pts[0]
                    draw.ellipse([hx - 16, hy - 16, hx + 16, hy + 16], fill=sc)

                    parent_dx, parent_dy = (body[0]["x"] - body[1]["x"], body[0]["y"] - body[1]["y"]) if len(body) > 1 else (0, 1)

                    if parent_dx == parent_dy == 0:
                        parent_dy = 1

                    ex, ey, ox, oy = parent_dx * 8, -parent_dy * 8, -parent_dy * 10, -parent_dx * 10

                    for sig in (1, -1):
                        draw.ellipse([hx + ex + ox * sig - 5, hy + ey + oy * sig - 5, hx + ex + ox * sig + 5, hy + ey + oy * sig + 5], fill="white")
                        draw.ellipse(
                            [
                                hx + parent_dx * 12 + ox * sig - 2.5,
                                hy - parent_dy * 12 + oy * sig - 2.5,
                                hx + parent_dx * 12 + ox * sig + 2.5,
                                hy - parent_dy * 12 + oy * sig + 2.5,
                            ],
                            fill="black",
                        )

        bw = w * cell_size
        draw.rectangle([bw, 0, vw, vh], fill=self.panel)
        draw.text((bw + 20, 15), f"Turn: {d['turn']}", fill=self.txt, font_size=28, stroke_width=1, stroke_fill="black")

        y_off = 105

        for s in sorted(b["snakes"], key=lambda sn: 0 if sn.get("elimination") else 1):
            alive = not s.get("elimination")
            sc = self._c(s) if alive else tuple(int(c * 0.25 + 18 * 0.75) for c in self._c(s))

            draw.rounded_rectangle([bw + 20, y_off, bw + 45, y_off + 25], radius=4, fill=sc)
            draw.text((bw + 55, y_off + 2), s.get("name", "Snake")[:10], fill=self.txt, font_size=20, stroke_width=1, stroke_fill="black")
            draw.text((bw + 200, y_off + 2), f"Len: {s.get('length', 0):>3}", fill=self.txt, font_size=20, stroke_width=1, stroke_fill="black")

            hp = s.get("health", 0)
            draw.rounded_rectangle([bw + 20, y_off + 35, bw + 260, y_off + 61], radius=4, fill="#2A2A2A")

            if hp > 0:
                draw.rounded_rectangle([bw + 20, y_off + 35, bw + 20 + int(240 * (hp / 100)), y_off + 61], radius=4, fill=sc)

            draw.text((bw + 140, y_off + 48), f"Health: {hp}/100", fill=self.txt, font_size=20, stroke_width=1, stroke_fill="black", anchor="mm")

            if not alive:
                draw.text(
                    (bw + 55, y_off - 25),
                    s.get("elimination", {}).get("cause", "Eliminated").upper(),
                    fill="#FF6666",
                    font_size=20,
                    stroke_width=1,
                    stroke_fill="black",
                )

            y_off += 125

        return img.convert("RGB")

    def _c(self, s: dict) -> tuple:
        """Extracts the RGB color."""
        c = s.get("customizations", {}).get("color", "#999999")

        try:
            r = tuple(c[:3]) if isinstance(c, list) else ImageColor.getrgb(c)
            return (r[0], r[1], r[2])

        except (ValueError, TypeError, KeyError, IndexError):
            return (153, 153, 153)
