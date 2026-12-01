"""Run and verify the frozen known-correspondence COLMAP initialization."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Sequence

from .colmap import (
    Calibration, ColmapPipelineError, ExtractedColmapModel, IndexedView, ModelSummary,
    _DEGENERATE_TWO_VIEW_CONFIG,
    build_colmap_commands, build_model_converter_command, discover_sparse_models,
    extract_text_model, populate_known_camera_database, select_largest_model,
    validate_fixed_camera_database, validate_geometric_verification,
    validate_imported_raw_matches, write_matches_importer_file,
)


class ColmapCommandExit(RuntimeError):
    """Nonzero exit after the pinned process was actually started."""

    def __init__(self, command: str, returncode: int, stderr: Path) -> None:
        self.command = command
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"COLMAP {command} exited with {returncode}; see {stderr.name}")


def _mapper_exited_with_verified_empty_graph(
    error: ColmapCommandExit, database: Path, models: Path, pair_count: int, raw_rows: int,
) -> bool:
    """Recognize only the pinned mapper's known empty-graph exit, after it runs."""
    if error.command != "mapper" or error.returncode != 1 or pair_count <= 0 or raw_rows <= 0:
        return False
    try:
        if (any(models.iterdir()) or not database.is_file()
                or any(database.with_name(database.name + suffix).exists()
                       for suffix in ("-wal", "-shm", "-journal"))):
            return False
        with error.stderr.open("rb") as log:
            log.seek(max(0, error.stderr.stat().st_size - 8192))
            lines = log.read(8192).rstrip().splitlines()
        if (len(lines) < 2 or not re.fullmatch(
                rb"W\d{4} .* incremental_mapper\.cc:349\] No images with matches found in the database",
                lines[-2],
        ) or not re.fullmatch(
                rb"E\d{4} .* sfm\.cc:266\] failed to create sparse model", lines[-1],
        )):
            return False
        # The pinned COLMAP process has exited, and there must be no journal.
        # Query the finished DB read-only and never materialize the match blobs.
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            observed = db.execute("SELECT count(*), sum(rows) FROM matches").fetchone()
            if observed != (pair_count, raw_rows):
                return False
            invalid = db.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM matches AS m LEFT JOIN two_view_geometries AS g USING(pair_id)
                    WHERE typeof(m.rows) <> 'integer' OR m.rows <= 0 OR m.cols IS NOT 2
                       OR typeof(m.data) <> 'blob' OR length(m.data) <> m.rows * 8
                       OR g.pair_id IS NULL OR g.rows IS NOT 0 OR g.cols IS NOT 2
                       OR g.config IS NOT ? OR typeof(g.data) NOT IN ('null', 'blob')
                       OR coalesce(length(g.data), 0) <> 0
                ) OR EXISTS (
                    SELECT 1 FROM two_view_geometries AS g LEFT JOIN matches AS m USING(pair_id)
                    WHERE m.pair_id IS NULL
                )
            """, (_DEGENERATE_TWO_VIEW_CONFIG,)).fetchone()
            return invalid == (0,)
    except (OSError, sqlite3.Error):
        return False


@dataclass(frozen=True)
class ColmapExecution:
    root: Path
    selected: ModelSummary
    pair_count: int
    raw_row_count: int
    commands: tuple[dict[str, Any], ...]

    @property
    def database(self) -> Path:
        return self.root / "database.db"

    @property
    def text_model(self) -> Path:
        return self.root / "models_txt" / str(self.selected.directory_id)

    def outputs(self) -> dict[str, Path]:
        binary = self.root / "models" / str(self.selected.directory_id)
        return {
            "database": self.database,
            "matches": self.root / "all_pairs.txt",
            **{f"{name}_bin": binary / f"{name}.bin"
               for name in ("cameras", "images", "points3D")},
            **{f"{name}_txt": self.text_model / f"{name}.txt"
               for name in ("cameras", "images", "points3D")},
            **{
                f"log_{name}_{stream}": self.root / "logs" / f"{name}.{stream}.txt"
                for name in (
                    "01_database_creator", "02_matches_importer",
                    "03_mapper", "04_model_converter",
                )
                for stream in ("stdout", "stderr")
            },
        }


def execute_known_correspondences(
    work: Path,
    *,
    calibration: Calibration,
    width: int,
    height: int,
    views: Sequence[IndexedView],
    command_path: Callable[[Path], str],
    run_command: Callable[[Sequence[str], Path], dict[str, Any]],
) -> ColmapExecution:
    """Execute the Gate B/D command plan with a caller-owned pinned runner.

    Only the command transport and its local/container path mapping are
    injected. Camera handling, correspondence membership, and model selection
    are shared; this function does not retry a failed command.
    """
    database = work / "database.db"
    matches = work / "all_pairs.txt"
    empty_images = work / "empty_images"
    models = work / "models"
    text_models = work / "models_txt"
    logs = work / "logs"
    for directory in (empty_images, models, text_models, logs):
        directory.mkdir()
    plan = build_colmap_commands(
        database_path=command_path(database),
        match_list_path=command_path(matches),
        image_path=command_path(empty_images),
        output_path=command_path(models),
    )
    created = run_command(plan.database_creator, logs / "01_database_creator")
    populate_known_camera_database(
        database, calibration=calibration, width=width, height=height, views=views,
    )
    pair_count, raw_rows = write_matches_importer_file(matches, views)
    matched = run_command(plan.matches_importer, logs / "02_matches_importer")
    try:
        mapped = run_command(plan.mapper, logs / "03_mapper")
    except ColmapCommandExit as error:
        if _mapper_exited_with_verified_empty_graph(error, database, models, pair_count, raw_rows):
            raise ColmapPipelineError(
                "no_verified_pairs", f"{error}; imported pairs all had zero geometrically verified inliers",
            ) from error
        raise
    selected = select_largest_model(discover_sparse_models(models))
    converted = text_models / str(selected.directory_id)
    converted.mkdir()
    converter = build_model_converter_command(
        input_path=command_path(models / str(selected.directory_id)),
        output_path=command_path(converted),
    )
    exported = run_command(converter, logs / "04_model_converter")
    return ColmapExecution(
        work, selected, pair_count, raw_rows, (created, matched, mapped, exported),
    )


def validate_known_correspondences(
    work: Path,
    *,
    selected: ModelSummary,
    calibration: Calibration,
    width: int,
    height: int,
    views: Sequence[IndexedView],
) -> tuple[ExtractedColmapModel, int]:
    database = work / "database.db"
    validate_fixed_camera_database(
        database, calibration=calibration, width=width, height=height,
    )
    validate_imported_raw_matches(database, views)
    verified = validate_geometric_verification(database, views)
    model = extract_text_model(
        work / "models_txt" / str(selected.directory_id), summary=selected,
        views=views, calibration=calibration, width=width, height=height,
    )
    return model, sum(int(value) for value in verified.values())
