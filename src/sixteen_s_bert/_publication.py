import errno
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .contracts import operation_error, write_json


def publish_directory_no_replace(
    staging: Path,
    destination: Path,
) -> None:
    # Plain rename also supports filesystems lacking no-replace rename flags.
    if os.path.lexists(destination):
        raise OSError(
            errno.EEXIST,
            os.strerror(errno.EEXIST),
            str(destination),
        )

    os.rename(staging, destination)

def require_unowned_output_root(operation: str, output_root: Path) -> None:
    if os.path.lexists(output_root):
        raise operation_error(
            operation,
            "output_conflict",
            "The Operation Output Root already exists.",
            context={"output_root": str(output_root)},
        )


def create_private_sibling_staging(output_root: Path) -> Path:
    output_root.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.",
            suffix=".staging",
            dir=str(output_root.parent),
        )
    )


def discard_private_staging(staging: Path) -> None:
    if staging.exists():
        shutil.rmtree(staging)


def publish_operation_output(
    operation: str,
    staging: Path,
    output_root: Path,
    result: Mapping[str, Any],
) -> None:
    try:
        write_json(staging / "summary.json", result)
    except (OSError, UnicodeError) as error:
        raise operation_error(
            operation,
            "publication_failed",
            "Unable to write the private publication staging directory.",
            context={"output_root": str(output_root), "reason": str(error)},
        ) from error
    try:
        publish_directory_no_replace(staging, output_root)
    except OSError as error:
        code = (
            "output_conflict"
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY)
            else "publication_failed"
        )
        raise operation_error(
            operation,
            code,
            (
                "The Operation Output Root already exists."
                if code == "output_conflict"
                else "Unable to publish the Operation Output Root."
            ),
            context={"output_root": str(output_root), "reason": str(error)},
        ) from error
