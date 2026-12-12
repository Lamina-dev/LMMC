#!/usr/bin/env python3
"""Build the independent 64-bit libmpdec 4.0.1 test reference."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request


ARCHIVE_URL = "https://www.bytereef.org/software/mpdecimal/releases/mpdecimal-4.0.1.tar.gz"
ARCHIVE_SHA256 = "96d33abb4bb0070c7be0fed4246cd38416188325f820468214471938545b1ac8"
UNITS = (
    "basearith", "context", "constants", "convolute", "crt", "mpdecimal",
    "mpsignal", "difradix2", "fnt", "fourstep", "io", "mpalloc",
    "numbertheory", "sixstep", "transpose",
)


def build(output, cc, source_archive=None):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mpdecimal-", dir=output) as directory:
        work = Path(directory)
        digest = hashlib.sha256()
        if source_archive is None:
            archive = work / "mpdecimal-4.0.1.tar.gz"
            with urllib.request.urlopen(ARCHIVE_URL, timeout=None) as response, archive.open("wb") as dest:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    dest.write(chunk)
        else:
            archive = source_archive.resolve()
            with archive.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256")
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("libmpdec archive does not match the pinned SHA-256")
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(work, filter="data")
        src = work / "mpdecimal-4.0.1/libmpdec"
        header = (src / "mpdecimal.h.in").read_bytes()
        (src / "mpdecimal.h").write_bytes(
            header.replace(b"@MPD_HEADER_CONFIG@", b"#define MPD_CONFIG_64 1"))
        suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
        library = work / ("libmpdec-4.0.1" + suffix)
        command = [cc, "-dynamiclib" if sys.platform == "darwin" else "-shared",
                   "-O2", "-std=c99", "-DCONFIG_64", "-DANSI", "-DHAVE_UINT128_T"]
        if os.name != "nt":
            command.append("-fPIC")
        command += ["-I" + str(src), *(str(src / (unit + ".c")) for unit in UNITS),
                    "-lm", "-o", str(library)]
        env = os.environ.copy()
        env.update({name: str(work) for name in ("TMPDIR", "TMP", "TEMP")})
        print("Building pinned libmpdec 4.0.1 reference", file=sys.stderr)
        subprocess.run(command, cwd=work, env=env, check=True, stdout=sys.stderr)
        destination = output / library.name
        shutil.move(str(library), destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"))
    parser.add_argument("--archive", type=Path, help="Reuse a downloaded archive with the pinned SHA-256")
    args = parser.parse_args()
    if struct.calcsize("P") != 8:
        parser.error("the Decimal reference requires a native 64-bit host")
    try:
        library = build(args.output_dir.resolve(), args.cc, args.archive)
    except (OSError, ValueError, tarfile.TarError, urllib.error.URLError,
            subprocess.CalledProcessError) as error:
        print("::error::Decimal reference build failed: " + str(error), file=sys.stderr)
        return 1
    print(library)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
