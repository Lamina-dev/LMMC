"""Run the pinned public General Decimal Arithmetic corpus through the C SDK.

The archive is an external test input, never a production dependency. Explicit
operation selection supports focused checks; the default reports every missing
retained operation as a failure. Retired digit logic and rich formatting are
reported as exclusions. DPD interchange, X3.274 subset mode, obsolete GDA
rescale/trim and legacy transcendental context limits have distinct contracts.
The native qrescale API and current context bounds have separate SDK tests.
"""

import argparse
from collections import Counter
import decimal
import hashlib
import json
from pathlib import Path
import os
import re
import sys
import zipfile

sys.dont_write_bytecode = True
from verify import ARITIES, Library

ARCHIVE_SHA256 = "b70a224cd52e82b7a8150aedac5efa2d0cb3941696fd829bdbe674f9f65c3926"
ROUNDING = {"up": 0, "down": 1, "ceiling": 2, "floor": 3,
            "half_up": 4, "half_down": 5, "half_even": 6, "05up": 7}
FLAGS = {"clamped": 1, "conversion_syntax": 2, "division_by_zero": 4,
         "division_impossible": 8, "division_undefined": 0x10,
         "invalid_context": 0x80, "invalid_operation": 0x100,
         "insufficient_storage": 0x200, "inexact": 0x40, "overflow": 0x800,
         "rounded": 0x1000, "subnormal": 0x2000, "underflow": 0x4000}
# 4.0.1 accepts these wider contexts. Its pinned runtest.c explicitly skips
# these eighteen cases, which exercise earlier transcendental context limits.
LEGACY_CONTEXT_CASES = {
    "expx901", "expx902", "expx903", "expx905",
    "lnx901", "lnx902", "lnx903", "lnx905",
    "logx901", "logx902", "logx903", "logx905",
    "powx1183", "powx1184", "powx4001", "powx4002", "powx4003", "powx4005",
}
LEGACY_OPERAND_CASES = {"powx4008", "powx4010", "powx4012", "powx4014"}
# The non-correctly-rounded power contract permits these documented 4.0.1
# status differences. Keep corpus expectations intact and require independent
# reference execution before classifying either difference.
POWER_TININESS_CASES = {"pwsx803", "pwsx805"}
OPERATIONS = {
    "apply": "create_decimal", "tosci": "create_decimal",
    "comparesig": "compare_signal", "comparetotal": "compare_total",
    "comparetotmag": "compare_total_mag", "copyabs": "copy_abs",
    "copynegate": "copy_negate", "copysign": "copy_sign", "divideint": "divint",
    "power": "pow", "maxmag": "max_mag", "minmag": "min_mag",
    "nextminus": "next_minus", "nextplus": "next_plus", "nexttoward": "next_toward",
    "remaindernear": "remainder_near", "samequantum": "same_quantum",
    "squareroot": "sqrt", "tointegral": "round_to_int", "tointegralx": "round_to_intx",
    "canonical": "copy",
}
TOKEN = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\S+")


def tokens(line):
    result = []
    for match in TOKEN.finditer(line):
        token = match.group()
        if token.startswith("--"):
            break
        if token[0] in "'\"":
            quote = token[0]
            if len(token) < 2 or token[-1] != quote:
                raise ValueError("unterminated quoted token")
            token = token[1:-1].replace(quote * 2, quote)
        result.append(token)
    return result


def cases(archive, filename="testall.decTest"):
    names = {name.lower(): name for name in archive.namelist()}
    filename = names[filename.lower()]
    settings = dict(clamp=0, extended=1)
    for line_number, line in enumerate(archive.read(filename).decode("ascii").splitlines(), 1):
        words = tokens(line)
        if not words:
            continue
        if words[0].endswith(":"):
            if len(words) != 2:
                raise ValueError((filename, line_number, words))
            name, value = words[0][:-1].lower(), words[1].lower()
            if name == "dectest":
                yield from cases(archive, value + ".decTest")
            elif name == "rounding":
                settings[name] = value
            elif name != "version":
                settings[name] = int(value)
            continue
        arrow = words.index("->")
        if arrow < 3 or arrow + 1 >= len(words):
            raise ValueError((filename, line_number, words))
        yield dict(source=filename, line=line_number, name=words[0], operation=words[1].lower(),
                   inputs=words[2:arrow], expected=words[arrow + 1],
                   conditions=[word.lower() for word in words[arrow + 2:]], settings=dict(settings))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runtime-directory", action="append", type=Path, default=[])
    parser.add_argument("--operations", nargs="+")
    parser.add_argument("--failures", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference-library", type=Path,
                        default=os.environ.get("LMMC_DECIMAL_REFERENCE_LIBRARY"),
                        help="Independent 64-bit libmpdec 4.0.1 shared library")
    arguments = parser.parse_args()
    digest = hashlib.sha256(arguments.archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("decTest archive differs from the recorded reference: " + digest)
    if not arguments.reference_library:
        parser.error("--reference-library or LMMC_DECIMAL_REFERENCE_LIBRARY is required")
    from mpdec import Reference
    reference = Reference(arguments.reference_library, arguments.runtime_directory)
    library = None
    selected = set(arguments.operations) if arguments.operations else None
    failures, unsupported, exclusions, operations = [], Counter(), Counter(), Counter()
    deviations = []
    total = 0
    try:
        library = Library(arguments.library, arguments.runtime_directory)
        with zipfile.ZipFile(arguments.archive) as archive:
            for item in cases(archive):
                total += 1
                operation, settings = item["operation"], item["settings"]
                if selected is not None and operation not in selected:
                    exclusions["outside_explicit_operation_selection"] += 1
                    continue
                if settings["extended"] != 1:
                    exclusions["X3.274_subset_mode"] += 1
                    continue
                if any("#" in value for value in item["inputs"] + [item["expected"]]):
                    exclusions["DPD_interchange_or_null_reference"] += 1
                    continue
                if (not 1 <= settings["precision"] <= 999999999999999999 or
                        not 0 <= settings["maxexponent"] <= 999999999999999999 or
                        not -999999999999999999 <= settings["minexponent"] <= 0):
                    exclusions["context_outside_4.0.1_public_bounds"] += 1
                    continue
                if operation in ("and", "or", "xor", "invert", "shift", "rotate", "toeng"):
                    exclusions["retired_digit_logic_or_formatting"] += 1
                    continue
                if operation == "rescale":
                    exclusions["obsolete_GDA_rescale_distinct_from_native_qrescale"] += 1
                    continue
                if operation == "trim":
                    exclusions["obsolete_GDA_trim_outside_public_4.0.1_API"] += 1
                    continue
                if item["name"] in LEGACY_CONTEXT_CASES:
                    exclusions["legacy_transcendental_context_bounds"] += 1
                    continue
                if item["name"] in LEGACY_OPERAND_CASES:
                    exclusions["legacy_transcendental_operand_bounds"] += 1
                    continue
                mapped = OPERATIONS.get(operation, operation)
                if mapped not in ARITIES and mapped != "create_decimal":
                    unsupported[operation] += 1
                    continue
                case = dict(operation=mapped, inputs=item["inputs"], precision=settings["precision"],
                            emax=settings["maxexponent"], emin=settings["minexponent"],
                            round=ROUNDING[settings["rounding"]], clamp=settings["clamp"])
                actual, status = library.evaluate(case, allow_input_conditions=True)
                expected_status = sum(FLAGS[name] for name in set(item["conditions"]))
                operations[operation] += 1
                equal = actual == item["expected"] if operation in ("tosci", "class") else (
                    decimal.Decimal(actual).as_tuple() == decimal.Decimal(item["expected"]).as_tuple())
                if not equal or status != expected_status:
                    difference = dict(item, case=case, actual=actual, status=status,
                                      expected_status=expected_status)
                    if item["name"] in POWER_TININESS_CASES:
                        reference_value, reference_status = reference.evaluate(case)
                        difference.update(reference_value=reference_value, reference_status=reference_status)
                        if (equal and expected_status == 0x1040 and status == 0x7040 and
                                reference_status == status and
                                decimal.Decimal(reference_value).as_tuple() == decimal.Decimal(actual).as_tuple()):
                            deviations.append(dict(difference, contract="4.0.1_power_boundary_tininess"))
                            continue
                    failures.append(difference)
    finally:
        if library is not None:
            library.close()
        reference.close()
    if arguments.failures:
        arguments.failures.write_text(json.dumps(failures, indent=2))
    report = dict(archive_sha256=digest, encountered=total, executed=sum(operations.values()),
                  operations=dict(operations), exclusions=dict(exclusions), unsupported=dict(unsupported),
                  decimal_reference=reference.version, reference_library=str(reference.path),
                  reference_sha256=reference.sha256, contract_deviations=deviations, failures=len(failures))
    if arguments.report:
        arguments.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    for failure in failures[:20]:
        print(json.dumps(failure))
    return bool(failures or unsupported or not operations)


if __name__ == "__main__":
    raise SystemExit(main())
