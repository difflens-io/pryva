from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def offset(self, dx: int, dy: int) -> "Box":
        return Box(self.x + dx, self.y + dy, self.width, self.height)

    def clamp(self, frame_width: int, frame_height: int) -> "Box":
        x1 = max(0, min(frame_width, self.x))
        y1 = max(0, min(frame_height, self.y))
        x2 = max(x1, min(frame_width, self.right))
        y2 = max(y1, min(frame_height, self.bottom))
        return Box(x1, y1, x2 - x1, y2 - y1)

