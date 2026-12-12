"""Exercise the public shared-library ABI against independent test references."""

import argparse
import ctypes as C
import decimal as D
import json
import os
import random
import struct
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Decimal validation requires Python assertions; do not use -O")


class Context(C.Structure):
    _fields_ = [(name, C.c_int64) for name in ("precision", "emax", "emin")]
    _fields_ += [(name, C.c_int) for name in ("round", "clamp")]


CONDITIONS = [(D.Clamped, 1), (D.InvalidOperation, 0x3BA),
              (D.DivisionByZero, 4), (D.Inexact, 0x40),
              (D.Overflow, 0x800), (D.Rounded, 0x1000),
              (D.Subnormal, 0x2000), (D.Underflow, 0x4000)]
EXACT_ARITIES = {"copy": 1, "copy_abs": 1, "copy_negate": 1, "copy_sign": 2}
QUERY_ARITIES = {"compare_total": 2, "compare_total_mag": 2, "class": 1, "same_quantum": 2}
TRANSCENDENTAL_ARITIES = {"sqrt": 1, "exp": 1, "ln": 1, "log10": 1, "pow": 2}
ARITIES = {
    "plus": 1, "minus": 1, "abs": 1, "add": 2, "subtract": 2,
    "multiply": 2, "divide": 2, "fma": 3,
    "compare": 2, "compare_signal": 2, "min": 2, "max": 2, "min_mag": 2, "max_mag": 2,
    "quantize": 2, "reduce": 1, "round_to_int": 1, "round_to_intx": 1,
    "next_minus": 1, "next_plus": 1, "next_toward": 2,
    "logb": 1, "scaleb": 2,
    "divint": 2, "remainder": 2, "remainder_near": 2, "powmod": 3,
    **EXACT_ARITIES, **QUERY_ARITIES, **TRANSCENDENTAL_ARITIES,
}


class Library:
    def __init__(self, path, runtime_directories=()):
        self.search_paths = [os.add_dll_directory(str(directory.resolve()))
                             for directory in runtime_directories] if os.name == "nt" else []
        self.dll = C.CDLL(str(Path(path).resolve()))
        self.functions = {}
        self.bind("new", C.c_void_p, C.c_void_p, C.POINTER(C.c_uint32))
        self.bind("delete", None, C.c_void_p)
        self.bind("context_init", C.c_int, C.POINTER(Context), C.c_int64)
        self.bind("set_text_exact_q", C.c_int, C.c_void_p, C.c_char_p,
                  C.c_size_t, C.POINTER(C.c_uint32))
        self.bind("set_text_q", C.c_int, C.c_void_p, C.c_char_p,
                  C.c_size_t, C.POINTER(Context), C.POINTER(C.c_uint32))
        self.bind("to_scientific", C.c_void_p, C.c_void_p, C.c_int,
                  C.c_void_p, C.POINTER(C.c_uint32))
        self.bind("buffer_free", None, C.c_void_p, C.c_void_p)
        self.bind("import_binary64_q", C.c_int, C.c_void_p, C.c_double, C.POINTER(C.c_uint32))
        self.bind("export_binary64_q", C.c_int, C.c_void_p, C.POINTER(C.c_double), C.POINTER(C.c_uint32))
        self.bind("sum_products_q", C.c_int, *([C.c_void_p] * 5), C.c_int,
                  C.POINTER(Context), C.POINTER(C.c_uint32))
        for name, arity in ARITIES.items():
            if name in QUERY_ARITIES:
                continue
            arguments = [C.c_void_p] * (arity + 1)
            if name not in EXACT_ARITIES:
                arguments.append(C.POINTER(Context))
            self.bind(name + "_q", C.c_int, *arguments, C.POINTER(C.c_uint32))
        for name in ("compare_total", "compare_total_mag"):
            self.bind(name + "_q", C.c_int, C.POINTER(C.c_int),
                      C.c_void_p, C.c_void_p, C.POINTER(C.c_uint32))
        self.bind("class_q", C.c_int, C.POINTER(C.c_char_p),
                  C.c_void_p, C.POINTER(Context), C.POINTER(C.c_uint32))
        self.bind("same_quantum", C.c_int, C.c_void_p, C.c_void_p)
        status = C.c_uint32()
        self.values = [self.functions["new"](None, C.byref(status)) for _ in range(4)]
        if status.value or not all(self.values):
            self.close()
            raise MemoryError("Decimal value creation")

    def bind(self, name, result, *arguments):
        function = getattr(self.dll, "lmmc_decimal_" + name)
        function.restype, function.argtypes = result, arguments
        self.functions[name] = function

    def close(self):
        for value in self.values:
            self.functions["delete"](value)
        self.values = []
        for directory in self.search_paths:
            directory.close()
        self.search_paths = []

    def text(self, value):
        status = C.c_uint32()
        result = self.functions["to_scientific"](value, 1, None, C.byref(status))
        if not result or status.value:
            raise AssertionError(("format", status.value))
        try:
            return C.string_at(result).decode("ascii")
        finally:
            self.functions["buffer_free"](result, None)

    def evaluate(self, case, allow_input_conditions=False):
        context = Context()
        assert self.functions["context_init"](C.byref(context), case["precision"])
        context.emax, context.emin = case["emax"], case["emin"]
        context.round, context.clamp = case["round"], case["clamp"]
        saved_context = bytes(context)
        status = C.c_uint32()
        operation, inputs = case["operation"], case["inputs"]
        result_text = None
        if operation == "create_decimal":
            text = inputs[0].encode("ascii")
            ok = self.functions["set_text_q"](self.values[3], text, len(text),
                                               C.byref(context), C.byref(status))
        else:
            for value, text in zip(self.values, inputs):
                text = text.encode("ascii")
                assert self.functions["set_text_exact_q"](value, text, len(text), C.byref(status))
                if not allow_input_conditions:
                    assert not status.value, ("exact input", case, status.value)
            if operation in ("compare_total", "compare_total_mag"):
                order = C.c_int()
                ok = self.functions[operation + "_q"](
                    C.byref(order), self.values[0], self.values[1], C.byref(status))
                result_text = str(order.value)
            elif operation == "class":
                name = C.c_char_p()
                ok = self.functions["class_q"](
                    C.byref(name), self.values[0], C.byref(context), C.byref(status))
                result_text = name.value.decode("ascii") if name.value else None
            elif operation == "same_quantum":
                result_text = str(self.functions["same_quantum"](self.values[0], self.values[1]))
                ok = True
            else:
                arguments = [self.values[3], *self.values[:len(inputs)]]
                if operation not in EXACT_ARITIES:
                    arguments.append(C.byref(context))
                ok = self.functions[operation + "_q"](*arguments, C.byref(status))
        assert ok and bytes(context) == saved_context, (case, status.value)
        if result_text is None:
            result_text = self.text(self.values[3])
        return result_text, status.value




def generated_cases():
    rng = random.Random(42)

    def number():
        coefficient = rng.randrange(10 ** rng.randrange(1, 36))
        return ("-" if rng.randrange(2) else "") + str(coefficient) + "0" * rng.randrange(4) + "E" + str(rng.randrange(-80, 81))

    for precision in (1, 2, 3, 15, 100, 200):
        for rounding in range(9):
            for _ in range(32):
                base = dict(precision=precision, round=rounding, clamp=rng.randrange(2),
                            emax=rng.choice((0, 2, 9, 99, 999)), emin=-rng.choice((0, 2, 9, 99, 999)))
                values = [number() for _ in range(3)]
                for operation, arity in {**ARITIES, "create_decimal": 1}.items():
                    if operation in TRANSCENDENTAL_ARITIES:
                        continue
                    yield dict(base, operation=operation, inputs=values[:arity])
    specials = ("0", "-0.00", "1", "-2", "Infinity", "-Infinity", "NaN12345", "-sNaN67890")
    for rounding in range(9):
        for a in specials:
            for b in specials:
                for operation in ("add", "subtract", "multiply", "divide", "fma"):
                    inputs = [a, b, "-sNaN42"] if operation == "fma" else [a, b]
                    yield dict(precision=3, round=rounding, clamp=0, emax=9, emin=-9,
                               operation=operation, inputs=inputs)
    for rounding in range(9):
        for a, b in (("1", "1e-999999999999999999"), ("1", "-1e-999999999999999999"),
                     ("1e999999999999999999", "1e-999999999999999999"),
                     ("1e-999999999999999999", "1e999999999999999999")):
            for operation in ("add", "subtract", "multiply", "divide"):
                yield dict(precision=15, round=rounding, clamp=0, emax=999999999999999999,
                           emin=-999999999999999999, operation=operation, inputs=[a, b])
    for precision in (1, 2, 3, 15, 100, 200):
        for rounding in range(9):
            for value in ("0.0001", "0.5", "1", "1.00000000000001", "2", "10"):
                for operation in ("sqrt", "exp", "ln", "log10"):
                    yield dict(precision=precision, round=rounding, clamp=0,
                               emax=999, emin=-999, operation=operation, inputs=[value])


def verify_exact(library):
    from reference import corpus

    count = 0
    for case in corpus()["cases"]:
        context = Context()
        assert library.functions["context_init"](C.byref(context), case["precision"])
        inputs = [Fraction(int(n), int(d)) for n, d in case["inputs"]]
        if case["operation"] == "complex_multiply":
            a, b, c, d = inputs
            actual = []
            for operands, subtract in (((a, c, b, d), 1), ((a, d, b, c), 0)):
                status = C.c_uint32()
                for value, operand in zip(library.values, operands):
                    power = operand.denominator.bit_length() - 1
                    assert operand.denominator == 1 << power
                    text = f"{operand.numerator * 5**power}E-{power}".encode("ascii")
                    assert library.functions["set_text_exact_q"](value, text, len(text), C.byref(status))
                assert not status.value
                assert library.functions["sum_products_q"](
                    library.values[3], *library.values, subtract, C.byref(context), C.byref(status))
                assert not status.value & ~0x1040, (case, status.value)
                actual.append(library.text(library.values[3]))
            expected = case["expected"]
        else:
            value = inputs[0]
            text, status = library.evaluate(dict(operation="divide",
                inputs=[str(value.numerator), str(value.denominator)],
                precision=case["precision"], emax=context.emax, emin=context.emin,
                round=6, clamp=0))
            assert not status & ~0x1040, (case, status)
            actual, expected = [text], [case["expected"]]
        for text, item in zip(actual, expected):
            coefficient = int(item["coefficient"]) * (-1 if item["negative"] else 1)
            value = Fraction(coefficient) * Fraction(10) ** item["exponent"]
            stored = D.Decimal(text)
            assert Fraction(stored) == value, (case, text, item)
            assert stored.is_signed() == item["negative"], (case, text, item)
            count += 1
    return count


def verify_binary64(library):
    rng = random.Random(42)
    count = 0
    for _ in range(2048):
        bits = rng.getrandbits(64)
        if (bits >> 52) & 0x7ff == 0x7ff:
            continue
        value = struct.unpack("d", struct.pack("Q", bits))[0]
        status = C.c_uint32()
        assert library.functions["import_binary64_q"](library.values[0], value, C.byref(status))
        actual = D.Decimal(library.text(library.values[0]))
        assert not status.value and Fraction(actual) == Fraction.from_float(value), (bits, actual)
        assert actual.is_signed() == bool(bits >> 63)
        exported = C.c_double()
        assert library.functions["export_binary64_q"](library.values[0], C.byref(exported), C.byref(status))
        assert struct.unpack("Q", struct.pack("d", exported.value))[0] == bits
        assert not status.value & ~0x2000
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--failures", type=Path)
    parser.add_argument("--operations", nargs="+",
                        choices=sorted([*ARITIES, "create_decimal"]))
    parser.add_argument("--runtime-directory", action="append", type=Path, default=[])
    parser.add_argument("--reference-library", type=Path,
                        default=os.environ.get("LMMC_DECIMAL_REFERENCE_LIBRARY"),
                        help="Independent 64-bit libmpdec 4.0.1 shared library")
    arguments = parser.parse_args()
    if not arguments.reference_library:
        parser.error("--reference-library or LMMC_DECIMAL_REFERENCE_LIBRARY is required")
    from mpdec import Reference
    reference = Reference(arguments.reference_library, arguments.runtime_directory)
    library = None
    failures, total = [], 0
    try:
        library = Library(arguments.library, arguments.runtime_directory)
        cases = json.loads(arguments.cases.read_text()) if arguments.cases else generated_cases()
        for case in cases:
            if "case" in case:
                case = case["case"]
            if arguments.operations and case["operation"] not in arguments.operations:
                continue
            expected, expected_status = reference.evaluate(case)
            expected_flags = sorted(condition.__name__ for condition, mask in CONDITIONS if expected_status & mask)
            actual, status = library.evaluate(case)
            actual_flags = sorted(condition.__name__ for condition, mask in CONDITIONS if status & mask)
            total += 1
            equal = actual == expected if case["operation"] == "class" else (
                D.Decimal(actual).as_tuple() == D.Decimal(expected).as_tuple())
            if not equal or status != expected_status:
                failures.append(dict(case=case, expected=expected, expected_flags=expected_flags,
                                     expected_status=expected_status, actual=actual,
                                     actual_flags=actual_flags, status=status))
        binary_cases = verify_binary64(library) if not arguments.cases else 0
        exact_cases = verify_exact(library) if not arguments.cases else 0
    finally:
        if library is not None:
            library.close()
        reference.close()
    if arguments.failures:
        arguments.failures.write_text(json.dumps(failures, indent=2))
    print(json.dumps(dict(seed=42, decimal_reference=reference.version,
                         reference_library=str(reference.path), reference_sha256=reference.sha256,
                         arithmetic_cases=total, binary64_cases=binary_cases,
                         exact_rational_cases=exact_cases, failures=len(failures))))
    for failure in failures[:20]:
        print(json.dumps(failure))
    return bool(failures or not total)


if __name__ == "__main__":
    raise SystemExit(main())
