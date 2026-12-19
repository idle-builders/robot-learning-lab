"""Shared helpers of the section modules (torso.py, neck.py): skeleton values in place of files, the builders' file saves
captured in memory, and the draft level's rounding stubs. Not a section module (parts.py skips names starting with _).

- `dump` / `load`: JSON with numpy arrays and tuples kept (a function's result in the skeleton comes back as it was returned).
- `Virtual(path, value)`: a path whose read_text() gives a skeleton value as JSON: a builder that reads a data file of another
  section reads the skeleton instead, the file itself is never opened (the read recorder sees nothing).
- `Root(root, {relative path: value})`: a builder's ROOT whose `/` gives a Virtual for those paths, a normal path otherwise.
- `NoManifest(path)`: a path that raises when it is read (the whole-body manifest, as arm.py's _NoManifest).
- `capture_saves()`: a stand-in motor_refit module whose save() keeps each part's shape instead of writing STEP / npz files.
- `swapped(obj, **attrs)`: attributes replaced for the duration of a with block."""
from __future__ import annotations

import contextlib
import json
import sys
import types
from pathlib import Path, PosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def _enc(v):
    if isinstance(v, np.ndarray):
        return {"__nd__": v.tolist(), "dtype": str(v.dtype)}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, tuple):
        return {"__tuple__": [_enc(x) for x in v]}
    if isinstance(v, dict):
        return {str(k): _enc(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_enc(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v


def _dec(v):
    if isinstance(v, dict):
        if "__nd__" in v:
            return np.array(v["__nd__"], dtype=v.get("dtype") or None)
        if "__tuple__" in v:
            return tuple(_dec(x) for x in v["__tuple__"])
        return {k: _dec(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_dec(x) for x in v]
    return v


def dump(v) -> str:
    return json.dumps(_enc(v), indent=1) + "\n"


def load(text: str):
    return _dec(json.loads(text))


def encoded(v):
    return _enc(v)


def decoded(v):
    return _dec(v)


class Virtual(PosixPath):
    """A path whose content is a skeleton value (read_text gives it as JSON)."""

    def __init__(self, *a, value=None):
        super().__init__(*a)
        self._value = value

    def read_text(self, *a, **k):
        return json.dumps(self._value)

    def exists(self, *a, **k):
        return True

    def is_file(self, *a, **k):
        return True


class Root(PosixPath):
    """A ROOT stand-in: ROOT / "<relative path>" gives a Virtual for the mapped paths, a plain path otherwise."""

    def __init__(self, *a, mapped=None):
        super().__init__(*a)
        self._mapped = dict(mapped or {})

    def __truediv__(self, key):
        p = Path(str(self)) / key
        rel = str(p.relative_to(str(self)))
        if rel in self._mapped:
            return Virtual(str(p), value=self._mapped[rel])
        return p


class NoManifest(PosixPath):
    """The whole-body manifest: reading it fails loudly (add what the component needs to its skeleton)."""

    def open(self, *a, **k):
        raise RuntimeError(f"a component read the whole-body manifest {self}: add what it needs to its skeleton")

    def read_text(self, *a, **k):
        self.open()

    def read_bytes(self, *a, **k):
        self.open()


def solids_of(shape) -> list:
    """build123d solids of an OCP shape or a build123d shape."""
    from build123d import Compound, Shape, Solid
    if not isinstance(shape, Shape):
        shape = Compound(shape)
    sols = list(shape.solids())
    return [s if isinstance(s, Solid) else Solid(s.wrapped) for s in sols]


def capture_saves(saved: dict):
    """A stand-in motor_refit module (only save / compound / PARTS): save(name, shape, kind) keeps the shape in `saved`
    and returns the record fields the builders read (volume, validity)."""
    m = types.ModuleType("motor_refit")
    m.PARTS = None

    def save(name, shape, kind="printed"):
        sols = solids_of(shape)
        saved[name] = sols
        return dict(volume_mm3=round(float(sum(s.volume for s in sols)), 3), native_solid_count=len(sols),
                    native_validity=[bool(s.is_valid) for s in sols], kind=kind)

    def compound(shapes):
        from build123d import Compound
        from build123d import Shape
        return Compound(children=[s if isinstance(s, Shape) else solids_of(s)[0] for s in shapes]).wrapped

    m.save = save
    m.compound = compound
    return m


@contextlib.contextmanager
def swapped(obj, **attrs):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def install_module(name, module):
    sys.modules[name] = module
    return module
