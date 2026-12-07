"""Client for a user-supplied Slay the Spire 2 headless C# host."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil

from ._stdio import StdioBackend


@dataclass(frozen=True, slots=True)
class STS2Config:
    game_dir: Path | None = None
    host: Path | None = None
    host_args: tuple[str, ...] = ()
    compact_observation: bool = True
    short_step: bool = True
    creature_cache: bool = True
    map_cache: bool = True


class STS2CSharpBackend(StdioBackend):
    def __init__(self, config: STS2Config | None = None) -> None:
        config = config or STS2Config()
        game_dir = config.game_dir or (Path(os.environ["STS2_GAME_DIR"]) if os.environ.get("STS2_GAME_DIR") else None)
        if game_dir is None or not game_dir.expanduser().is_dir():
            raise RuntimeError("Set STS2_GAME_DIR or STS2Config.game_dir to your local Slay the Spire 2 installation")
        game_dir = game_dir.expanduser().resolve()
        host = config.host or (Path(os.environ["OPENSTS_STS2_HOST"]) if os.environ.get("OPENSTS_STS2_HOST") else None)
        if host is None:
            host = next((path for name in ("OpenSTSHost", "OpenSTSHost.exe", "OpenSTSHost.dll")
                         if (path := game_dir / name).is_file()), None)
        elif not host.is_absolute():
            host = host.expanduser()
            if not host.is_file():
                found = shutil.which(str(host))
                host = Path(found) if found else game_dir / host
        if host is None or not host.is_file():
            raise RuntimeError("Supply an OpenSTS-compatible C# host via OPENSTS_STS2_HOST or STS2Config.host. "
                               "The adapter protocol is documented in docs/architecture.md.")
        command = [str(host.absolute()), *config.host_args]
        if host.suffix.lower() == ".dll":
            dotnet = shutil.which("dotnet")
            if dotnet is None:
                raise RuntimeError("Install the .NET runtime required by your host or supply a self-contained host executable")
            command.insert(0, dotnet)
        flags = ("creature_cache", "map_cache", "compact_observation", "short_step")
        env = {f"OPENSTS_{name.upper()}": "1" if getattr(config, name) else "0" for name in flags}
        super().__init__(command, env={"STS2_GAME_DIR": str(game_dir), **env},
                         compact_observation=config.compact_observation, short_step=config.short_step)
