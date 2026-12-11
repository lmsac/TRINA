import importlib
import importlib.util
import sys
import tempfile
import threading
from pathlib import Path


_VENDOR_LOAD_LOCK = threading.RLock()


def load_vendor_package(
    vendor_dir: Path, *, force_reload: bool = False, write_bytecode: bool = True
):
    with _VENDOR_LOAD_LOCK:
        return _load_vendor_package(
            vendor_dir,
            force_reload=force_reload,
            write_bytecode=write_bytecode,
        )


def _load_vendor_package(
    vendor_dir: Path, *, force_reload: bool, write_bytecode: bool
):
    vendor_dir = vendor_dir.resolve()
    init_path = vendor_dir / "__init__.py"
    if not init_path.exists():
        raise FileNotFoundError(
            f"Vendored Model Runtime package is missing: {init_path}"
        )

    package_name = "_local_mosaicbert_vendor"
    existing = sys.modules.get(package_name)
    if (
        not force_reload
        and existing is not None
        and getattr(existing, "__file__", None) == str(init_path)
    ):
        return existing

    previous_modules = {
        module_name: module
        for module_name, module in sys.modules.items()
        if module_name == package_name
        or module_name.startswith(f"{package_name}.")
    }
    for module_name in previous_modules:
        sys.modules.pop(module_name, None)
    previous_dont_write_bytecode = sys.dont_write_bytecode
    previous_pycache_prefix = sys.pycache_prefix
    isolated_cache = None
    if not write_bytecode:
        isolated_cache = tempfile.TemporaryDirectory(
            prefix="sixteen-s-bert-source-only-"
        )
        sys.dont_write_bytecode = True
        sys.pycache_prefix = isolated_cache.name
    try:
        importlib.invalidate_caches()
        spec = importlib.util.spec_from_file_location(
            package_name,
            init_path,
            submodule_search_locations=[str(vendor_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not load Vendored Model Runtime from {vendor_dir}"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = module
        spec.loader.exec_module(module)
    except BaseException:
        for module_name in tuple(sys.modules):
            if module_name == package_name or module_name.startswith(
                f"{package_name}."
            ):
                sys.modules.pop(module_name, None)
        sys.modules.update(previous_modules)
        raise
    finally:
        sys.dont_write_bytecode = previous_dont_write_bytecode
        sys.pycache_prefix = previous_pycache_prefix
        if isolated_cache is not None:
            isolated_cache.cleanup()
    return module
