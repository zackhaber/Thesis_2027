"""Draw the simulation board and overlays on the canvas."""

from .constants import Position
from env.game_modes import GameMode
from env.knowledge import KnowledgeMode


class BoardDrawing:
    def _cell_box(self, position: Position) -> tuple[float, float, float, float]:
        row, col = position
        left = self._offset_x + col * self._cell_size
        top = self._offset_y + row * self._cell_size
        return left, top, left + self._cell_size, top + self._cell_size

    def _draw_circle(self, position: Position, inset: float, fill: str, outline: str, width: int = 2) -> None:
        left, top, right, bottom = self._cell_box(position)
        margin = self._cell_size * inset
        self.canvas.create_oval(left + margin, top + margin, right - margin, bottom - margin, fill=fill, outline=outline, width=width)

    def _draw_grid(self) -> None:
        if not self.environment:
            return
        if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
            belief = self.perception.pursuer_belief
            for r in range(self.environment.scenario.rows):
                for c in range(self.environment.scenario.cols):
                    position = (r, c)
                    if position in belief.contaminated_cells:
                        fill = "#cbd5e1"
                    elif position in belief.explored_cells:
                        fill = "#1e293b"
                    else:
                        fill = "#0b1220"
                    self.canvas.create_rectangle(*self._cell_box(position), fill=fill, outline="#334155")
            return
        for r in range(self.environment.scenario.rows):
            for c in range(self.environment.scenario.cols):
                self.canvas.create_rectangle(*self._cell_box((r, c)), fill="#1e293b", outline="#334155")

    def _draw_goals(self) -> None:
        if self.environment:
            if self.mode == GameMode.CAPTURE_THE_FLAG:
                for base in self.environment.scenario.bases:
                    self.canvas.create_rectangle(*self._cell_box(base), fill="#164e63", outline="#67e8f9", width=2)
                self.canvas.create_rectangle(*self._cell_box(self.environment.scenario.goals[0]), outline="#f8d66d", width=3)
                return
            goals = self.environment.scenario.goals
            if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
                goals = tuple(self.perception.pursuer_belief.known_goals)
            for g in goals:
                self.canvas.create_rectangle(*self._cell_box(g), fill="#d4a72c", outline="#f8d66d")

    def _draw_barrels(self) -> None:
        if self.environment:
            barrels = self.environment.scenario.barrels
            if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
                barrels = self.perception.pursuer_belief.known_barrels
            for b in barrels:
                self._draw_circle(b, inset=0.16, fill="#8b5e3c", outline="#d9a066")

    def _draw_walls(self) -> None:
        if not self.environment:
            return
        line_width = max(3, int(self._cell_size * 0.08))
        walls = self.environment.scenario.walls
        if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
            walls = self.perception.pursuer_belief.known_walls
        for pos, direction in walls:
            left, top, right, bottom = self._cell_box(pos)
            edges = {"up": (left, top, right, top), "down": (left, bottom, right, bottom), "left": (left, top, left, bottom), "right": (right, top, right, bottom)}
            self.canvas.create_line(*edges[direction], fill="#60a5fa", width=line_width)

    def _draw_pursuers(self) -> None:
        if self.environment:
            for p in self.environment.state.pursuers:
                self._draw_circle(p, inset=0.20, fill="#39d98a", outline="#b7f7d0")

    def _draw_evaders(self) -> None:
        if self.environment:
            if self.mode == GameMode.CAPTURE_THE_FLAG:
                if self.knowledge == KnowledgeMode.UNKNOWN and not self.show_ground_truth:
                    if self.perception is not None:
                        belief = self.perception.pursuer_belief
                        for position in belief.visible_evaders:
                            fill = "#c084fc" if position == belief.visible_flag_carrier else "#f25f5c"
                            self._draw_circle(position, inset=0.18, fill=fill, outline="#ffd1d0")
                    return
                for index, position in enumerate(self.environment.state.evaders):
                    fill = "#c084fc" if index == self.environment.state.flag_carrier else "#f25f5c"
                    self._draw_circle(position, inset=0.18, fill=fill, outline="#ffd1d0")
                return
            if self.knowledge != KnowledgeMode.UNKNOWN or self.perception is None:
                for e in self.environment.state.evaders:
                    self._draw_circle(e, inset=0.18, fill="#f25f5c", outline="#ffd1d0")
                return
            if self.show_ground_truth:
                for e in self.environment.state.evaders:
                    self._draw_circle(e, inset=0.18, fill="#f25f5c", outline="#ffd1d0")
                return
            belief = self.perception.pursuer_belief
            for e in belief.visible_evaders:
                self._draw_circle(e, inset=0.18, fill="#f25f5c", outline="#ffd1d0")
            if belief.last_seen_evader is not None:
                last_seen = belief.last_seen_evader[0]
                if last_seen not in belief.visible_evaders:
                    left, top, right, bottom = self._cell_box(last_seen)
                    self.canvas.create_oval(
                        left + self._cell_size * 0.25,
                        top + self._cell_size * 0.25,
                        right - self._cell_size * 0.25,
                        bottom - self._cell_size * 0.25,
                        outline="#f25f5c",
                        width=3,
                        stipple="gray50",
                    )

    def _draw_ctf_flag(self) -> None:
        if not self.environment or self.mode != GameMode.CAPTURE_THE_FLAG:
            return
        if self.knowledge == KnowledgeMode.UNKNOWN and not self.show_ground_truth:
            if self.perception is None or self.perception.pursuer_belief.ctf_template is None:
                return
            belief = self.perception.pursuer_belief
            if belief.flag_taken:
                return
            position = belief.ctf_template.goals[0]
        else:
            if self.environment.state.flag_carrier is not None:
                return
            position = self.environment.scenario.goals[0]
        left, top, right, bottom = self._cell_box(position)
        x = left + (right - left) * 0.62
        y = top + (bottom - top) * 0.12
        size = (right - left) * 0.25
        self.canvas.create_line(x, y, x, y + size * 1.5, fill="#fff7cd", width=2)
        self.canvas.create_polygon(x, y, x + size, y + size * 0.35, x, y + size * 0.7, fill="#facc15", outline="#fff7cd")

    def _draw_ground_truth_overlay(self) -> None:
        if (
            not self.environment
            or self.knowledge != KnowledgeMode.UNKNOWN
            or not self.show_ground_truth
        ):
            return
        scenario = self.environment.scenario
        for barrel in scenario.barrels:
            self._draw_circle(barrel, inset=0.16, fill="#8b5e3c", outline="#f8d66d", width=2)
        for goal in scenario.goals:
            left, top, right, bottom = self._cell_box(goal)
            self.canvas.create_rectangle(
                left, top, right, bottom, outline="#f8d66d", width=2, stipple="gray50"
            )
        line_width = max(2, int(self._cell_size * 0.05))
        for position, direction in scenario.walls:
            left, top, right, bottom = self._cell_box(position)
            edges = {
                "up": (left, top, right, top),
                "down": (left, bottom, right, bottom),
                "left": (left, top, left, bottom),
                "right": (right, top, right, bottom),
            }
            self.canvas.create_line(*edges[direction], fill="#a78bfa", width=line_width, stipple="gray50")
        for evader in self.environment.state.evaders:
            self._draw_circle(evader, inset=0.18, fill="", outline="#f25f5c", width=3)

    def _draw(self) -> None:
        if not self.environment:
            return

        self.canvas.delete("all")
        scenario = self.environment.scenario
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()

        self._cell_size = min((canvas_w - 20) / scenario.cols, (canvas_h - 20) / scenario.rows)
        self._offset_x = (canvas_w - self._cell_size * scenario.cols) / 2
        self._offset_y = (canvas_h - self._cell_size * scenario.rows) / 2

        self._draw_grid()
        self._draw_ground_truth_overlay()
        self._draw_goals()
        self._draw_barrels()
        self._draw_walls()
        self._draw_pursuers()
        self._draw_evaders()
        self._draw_ctf_flag()
