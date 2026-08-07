from __future__ import annotations

import subprocess
import time

from .config import AppConfig


class AlertManager:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._last_alert_at = 0.0

    def trigger(self, kind: str, message: str) -> bool:
        now = time.monotonic()
        if now - self._last_alert_at < self.config.alert_cooldown_seconds:
            return False
        self._last_alert_at = now
        print(f"\a[{kind}] {message}")
        if not self.config.alert_command:
            return True
        command = [
            part.format(kind=kind, message=message.replace('"', "'"), app="Pryva")
            for part in self.config.alert_command
        ]
        try:
            subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
        return True

