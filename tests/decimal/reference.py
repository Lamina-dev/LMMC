"""Generate finite Decimal acceptance cases using exact integer arithmetic.

The expected tuples encode numeric values, with trailing coefficient zeros
removed. Quantum, signed-zero and status expectations belong to their own
cases. Complex multiplication rounds each exact component once. Binary64
inputs retain their exact rational values before decimal rounding.
"""

import json
import random
from fractions import Fraction


def rounded(value, precision):
    negative = value < 0
    value = abs(value)
    if not value:
        return {"negative": negative, "coefficient": "0", "exponent": 0}
    numerator, denominator = value.numerator, value.denominator
    order = len(str(numerator)) - len(str(denominator))
    if order >= 0:
        below = numerator < denominator * 10**order
    else:
        below = numerator * 10**-order < denominator
    if below:
        order -= 1
    exponent = order - precision + 1
    if exponent >= 0:
        denominator *= 10**exponent
    else:
        numerator *= 10**-exponent
    coefficient, remainder = divmod(numerator, denominator)
    if 2 * remainder > denominator or (
        2 * remainder == denominator and coefficient % 2
    ):
        coefficient += 1
    if coefficient == 10**precision:
        coefficient //= 10
        exponent += 1
    while coefficient % 10 == 0:
        coefficient //= 10
        exponent += 1
    return {
        "negative": negative,
        "coefficient": str(coefficient),
        "exponent": exponent,
    }


def ratio(value):
    return [str(value.numerator), str(value.denominator)]


def corpus():
    cases = []
    complex_inputs = [
        ("scaled", Fraction(3 * 2**1022), Fraction(2**1022),
         Fraction(11, 8), Fraction(1, 2)),
        ("cancelling", 1 + Fraction(1, 2**52), Fraction(1),
         1 - Fraction(1, 2**52), Fraction(1)),
        ("subnormal", Fraction(1, 2**1074), Fraction(1, 2**1074),
         Fraction(1, 2), Fraction(1, 2)),
    ]
    rng = random.Random(42)
    for index in range(32):
        inputs = [Fraction(rng.randrange(-2**53, 2**53), 2**52)
                  for _ in range(4)]
        complex_inputs.append((f"seed42_{index}", *inputs))
    for precision in (15, 100, 200):
        for name, a, b, c, d in complex_inputs:
            real, imag = a * c - b * d, a * d + b * c
            cases.append({
                "name": name,
                "operation": "complex_multiply",
                "precision": precision,
                "inputs": [ratio(x) for x in (a, b, c, d)],
                "exact": [ratio(real), ratio(imag)],
                "expected": [rounded(real, precision), rounded(imag, precision)],
            })
        for name, value in (
            ("midpoint_even", Fraction("1.000000000000005")),
            ("midpoint_odd", Fraction("1.000000000000015")),
            ("integer", Fraction("1.00000000000000")),
            ("above_integer", Fraction("1.00000000000001")),
            ("below_integer", Fraction("0.999999999999999")),
            ("import_above_one", 1 + Fraction(1, 2**52)),
            ("import_below_one", 1 - Fraction(1, 2**53)),
            ("third", Fraction(1, 3)),
            ("negative_third", Fraction(-1, 3)),
        ):
            cases.append({
                "name": name,
                "operation": "approximate",
                "precision": precision,
                "inputs": [ratio(value)],
                "stored_integer": value.denominator == 1,
                "expected": rounded(value, precision),
            })
    return {
        "rounding": "half_even",
        "complex_boundary": "exact_products_and_sum_then_one_round_per_component",
        "seed": 42,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(corpus(), indent=2))
