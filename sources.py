#
# sources.py
#
# D. Clarke
#
# Reads a sources file, which lists where the measurements for one ensemble live.
# make_table.py takes it as its only positional argument. The file is a list of
# sections; each section is one source and starts with a header naming its type,
# optionally followed by a label used in log messages:
#
#   # b7054
#   [binary]
#   path   = /work/data/dbollweg/nt16/binary_files/b7054/dens10.bin
#   factor = 4/3
#
#   [densecode jishnu]
#   dirs          = /work/data/jishnu/b7054_measurements/_s*
#   pattern       = densl*.*
#   extra_pattern = d1_densl*.*
#
#   [densecode]
#   dirs          = /somewhere/else/_s33
#                   /somewhere/else/_s34         # continuation lines are indented
#   pattern       = dens0l*
#   extra_pattern = dens1l*
#   stream        = dir                          # file names hold no stream number
#
#   [simulateqcd]
#   dirs          = /somewhere/else/_s*
#   pattern       = *_taylor0_*
#   extra_pattern = *_taylor1_*
#
#   [densecode yuzhang]                          # one directory per configuration
#   dirs          = /somewhere/run_*_s*/run_*.*
#   pattern       = densl*
#   extra_pattern = dens_d1l*
#   stream_letter = s                            # files ..._33.100 are stream s33
#
# Types: [binary] (old GMP binary file), [densecode] and [simulateqcd] (one directory
# per stream, or per configuration, with one file or set of files per configuration).
# For the last two, pattern matches the main run (D1..D4) and extra_pattern the D1-only
# runs, and stream says where the stream name comes from: "file" (default;
# ..._<stream>.<config>) or "dir" (the directory name). Stream names are made canonical,
# so the same stream has the same name in every source: of _s33 or run_..._s33 only s33
# is kept, and stream_letter (optional) is put before names of digits only, for files
# that drop the letter. A configuration (stream and number) that two DenseCode or
# SIMULATeQCD sections both have is taken from the first, with a warning. A type may
# appear any number of times, so locations with different file names are simply
# different sections. '#' starts a comment.
# Relative paths are taken relative to the directory of the sources file, and globs
# are expanded here.
#
# Which types exist and which keys each takes is not fixed here: read_sources is
# given a schema {type: {key: Key}} (see SOURCE_TYPES in make_table.py), so a new
# measurement format only needs a new entry there.
#

import os
import glob
from dataclasses import dataclass, field
from typing import Any, Callable

from latqcdtools.base.utilities import naturalSort

from paramfile import real


@dataclass
class Key:
    """One allowed key of a source type: how to convert its value, and its default."""
    convert: Callable[[str, str], Any]   # (value, directory of the sources file) -> value
    required: bool = True
    default: Any = None


@dataclass
class Source:
    type: str
    label: str        # "type" or "type label", for messages
    where: str        # "file:line" of the section header
    opts: dict = field(default_factory=dict)


# --- value converters --------------------------------------------------------
def string(val: str, _base: str) -> str:
    return val


def number(val: str, _base: str) -> float:
    return real(val)


def choice(*allowed: str):
    """Converter that accepts one of the given words."""
    def convert(val: str, _base: str) -> str:
        if val not in allowed:
            raise ValueError(f"expected one of {', '.join(allowed)}, got {val!r}")
        return val
    return convert


def one_path(val: str, base: str) -> str:
    """A single existing file."""
    if len(val.split()) != 1:
        raise ValueError(f"expected one path, got {val!r}")
    path = os.path.join(base, os.path.expanduser(val))
    if not os.path.isfile(path):
        raise ValueError(f"no such file {path}")
    return path


def dir_globs(val: str, base: str) -> list[str]:
    """Whitespace-separated directories or globs; each must match at least one directory."""
    dirs = []
    for pat in val.split():
        hits = naturalSort(p for p in glob.glob(os.path.join(base, os.path.expanduser(pat)))
                           if os.path.isdir(p))
        if not hits:
            raise ValueError(f"{pat!r} matches no directory")
        dirs += [h for h in hits if h not in dirs]
    return dirs


# --- parser ------------------------------------------------------------------
def read_sources(path: str, schema: dict[str, dict[str, Key]]) -> list[Source]:
    """
    Parse a sources file → list of Source in file order, with every value converted
    and defaults filled in. Unknown types or keys, repeated or missing keys, and
    values that fail to convert are errors that name the file and line.
    """
    base = os.path.dirname(os.path.abspath(path))
    sources, raw, cur = [], [], None   # raw: per source, {key: [value, lineno]}

    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.split("#", 1)[0].rstrip()
            if not text.strip():
                continue
            where = f"{path}:{lineno}"
            if text.lstrip().startswith("["):
                if not text.strip().endswith("]"):
                    raise ValueError(f"{where}: bad section header {line.strip()!r}")
                words = text.strip()[1:-1].split()
                if not words or words[0] not in schema or len(words) > 2:
                    raise ValueError(f"{where}: expected [type] or [type label] with type one of "
                                     f"{', '.join(schema)}, got {line.strip()!r}")
                sources.append(Source(words[0], " ".join(words), where))
                raw.append({})
                cur = None
            elif text[0].isspace() and cur is not None:
                raw[-1][cur][0] += " " + text.strip()          # continuation line
            elif "=" in text:
                if not sources:
                    raise ValueError(f"{where}: 'key = value' before the first [type] header")
                key, val = (x.strip() for x in text.split("=", 1))
                if key not in schema[sources[-1].type]:
                    raise ValueError(f"{where}: unknown key {key!r} for [{sources[-1].type}] "
                                     f"(known: {', '.join(schema[sources[-1].type])})")
                if key in raw[-1]:
                    raise ValueError(f"{where}: {key} is set more than once in this section")
                raw[-1][key] = [val, lineno]
                cur = key
            else:
                raise ValueError(f"{where}: expected '[type]', 'key = value' or an indented "
                                 f"continuation line, got {line.strip()!r}")

    if not sources:
        raise ValueError(f"{path}: no sources")
    for src, vals in zip(sources, raw):
        for key, spec in schema[src.type].items():
            if key not in vals:
                if spec.required:
                    raise ValueError(f"{src.where}: [{src.label}] is missing {key}")
                src.opts[key] = spec.default
                continue
            val, lineno = vals[key]
            try:
                src.opts[key] = spec.convert(val, base)
            except (ValueError, ZeroDivisionError) as e:
                raise ValueError(f"{path}:{lineno}: {key}: {e}") from None
    return sources
