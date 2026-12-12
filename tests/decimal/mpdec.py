"""Test-only ctypes adapter for the independent 64-bit libmpdec 4.0.1 ABI."""

import ctypes as C
import hashlib
import os
from pathlib import Path


VERSION = "4.0.1"
ARCHIVE_SHA256 = "96d33abb4bb0070c7be0fed4246cd38416188325f820468214471938545b1ac8"


class Context(C.Structure):
    _fields_ = [(name, C.c_int64) for name in ("precision", "emax", "emin")]
    _fields_ += [(name, C.c_uint32) for name in ("traps", "status", "newtrap")]
    _fields_ += [(name, C.c_int) for name in ("round", "clamp", "allcr")]


class Reference:
    def __init__(self, path, runtime_directories=()):
        from verify import ARITIES, EXACT_ARITIES, QUERY_ARITIES

        self.path = Path(path).resolve()
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.search_paths = [os.add_dll_directory(str(directory.resolve()))
                             for directory in runtime_directories] if os.name == "nt" else []
        self.values = []
        try:
            self.dll = C.CDLL(str(self.path))
            self.bind("version", C.c_char_p)
            self.version = self.dll.mpd_version().decode("ascii")
            if self.version != VERSION:
                raise ValueError("reference must be libmpdec 4.0.1, got " + self.version)
            self.bind("defaultcontext", None, C.POINTER(Context))
            self.bind("qsetprec", C.c_int, C.POINTER(Context), C.c_int64)
            context = Context()
            self.dll.mpd_defaultcontext(C.byref(context))
            if not self.dll.mpd_qsetprec(C.byref(context), 1 << 32) or context.precision != 1 << 32:
                raise ValueError("reference must use the 64-bit libmpdec configuration")
            self.bind("qnew", C.c_void_p)
            self.bind("del", None, C.c_void_p)
            self.free = C.CFUNCTYPE(None, C.c_void_p).in_dll(self.dll, "mpd_free")
            self.bind("qset_string_exact", None, C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32))
            self.bind("qset_string", None, C.c_void_p, C.c_char_p,
                      C.POINTER(Context), C.POINTER(C.c_uint32))
            self.bind("to_sci", C.c_void_p, C.c_void_p, C.c_int)
            self.bind("to_eng", C.c_void_p, C.c_void_p, C.c_int)
            self.names = {"subtract": "sub", "multiply": "mul", "divide": "div",
                          "remainder": "rem", "remainder_near": "rem_near"}
            for name, arity in ARITIES.items():
                if name in QUERY_ARITIES:
                    continue
                arguments = [C.c_void_p] * (arity + 1)
                if name not in EXACT_ARITIES:
                    arguments.append(C.POINTER(Context))
                result = C.c_int if name in EXACT_ARITIES or name in ("compare", "compare_signal") else None
                self.bind("q" + self.names.get(name, name), result,
                          *arguments, C.POINTER(C.c_uint32))
            self.bind("cmp_total", C.c_int, C.c_void_p, C.c_void_p)
            self.bind("cmp_total_mag", C.c_int, C.c_void_p, C.c_void_p)
            self.bind("same_quantum", C.c_int, C.c_void_p, C.c_void_p)
            self.bind("class", C.c_char_p, C.c_void_p, C.POINTER(Context))
            for _ in range(4):
                value = self.dll.mpd_qnew()
                if not value:
                    raise MemoryError("reference value creation")
                self.values.append(value)
        except BaseException:
            self.close()
            raise

    def bind(self, name, result, *arguments):
        function = getattr(self.dll, "mpd_" + name)
        function.restype, function.argtypes = result, arguments

    def close(self):
        for value in self.values:
            self.dll.mpd_del(value)
        self.values = []
        for directory in self.search_paths:
            directory.close()
        self.search_paths = []

    def evaluate(self, case, allow_input_conditions=False):
        from verify import EXACT_ARITIES

        context = Context()
        self.dll.mpd_defaultcontext(C.byref(context))
        context.precision, context.emax, context.emin = case["precision"], case["emax"], case["emin"]
        context.round, context.clamp, context.traps = case["round"], case["clamp"], 0
        context.allcr = case.get("allcr", 1)
        status = C.c_uint32()
        operation, inputs = case["operation"], case["inputs"]
        if operation in ("create_decimal", "to_engineering"):
            self.dll.mpd_qset_string(self.values[3], inputs[0].encode("ascii"),
                                    C.byref(context), C.byref(status))
        else:
            for value, text in zip(self.values, inputs):
                self.dll.mpd_qset_string_exact(value, text.encode("ascii"), C.byref(status))
                if status.value and not allow_input_conditions:
                    raise AssertionError(("reference exact input", case, status.value))
            if operation in ("compare_total", "compare_total_mag", "same_quantum"):
                name = operation.replace("compare_", "cmp_")
                return str(getattr(self.dll, "mpd_" + name)(*self.values[:2])), status.value
            if operation == "class":
                return self.dll.mpd_class(self.values[0], C.byref(context)).decode("ascii"), status.value
            arguments = [self.values[3], *self.values[:len(inputs)]]
            if operation not in EXACT_ARITIES:
                arguments.append(C.byref(context))
            getattr(self.dll, "mpd_q" + self.names.get(operation, operation))(*arguments, C.byref(status))
        if status.value & 0x200:
            raise MemoryError(("reference operation", case, status.value))
        formatter = self.dll.mpd_to_eng if operation == "to_engineering" else self.dll.mpd_to_sci
        text = formatter(self.values[3], 1)
        if not text:
            raise MemoryError("reference formatting")
        try:
            return C.string_at(text).decode("ascii"), status.value
        finally:
            self.free(text)
