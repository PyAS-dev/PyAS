# Python Algebra System (PyAS)

**PyAS** is a modular Python-based algebra and calculus toolkit built on top of [SymPy](https://www.sympy.org/).  
It provides a user-friendly interface for solving equations, performing calculus operations, and evaluating mathematical functions, perfect for students, educators, and developers.

---

## Features

- **Algebra**: Solve equations, factor polynomials, find gcd/lcm, work with complex numbers, and more.  
- **Calculus**: Compute derivatives, integrals, limits, series expansions, and curve analysis.  
- **Functions**: Evaluate trigonometric, hyperbolic, logarithmic, exponential, and special functions.  
- **Systems**: Solve systems of equations and ODEs.
- **Linear Algebra**: Work with matrices, vectors and compute determinants, inverses, rref, rank and more.

---

## Modules

| Module | Description |
|--------|-------------|
| `core.py` | Core module which is contains the command line |
| `algebra.py` | Algebraic operations: factor, expand, solve, modular arithmetic and primes |
| `calculus.py` | Calculus toolkit: derivatives, integrals, limits, series and curve analysis |
| `functions.py` | Evaluate mathematical functions: trigonometric, logarithms, gamma functions and error function |
| `linear_algebra.py` | Work with matrix and vector operations such as determinant, inverse, rank and rref |

---

## Installation

### Required dependencies
- Python 3.10+
- `sympy` for symbolic computation
- `mpmath` as `sympy` uses it as an external dependency

### Optional dependencies

| Dependency | Location |
|---|---|
| `scipy` | `NIntegral`, `NSolveODE` |
| `numpy` | `NSolveODE` |

### Install SymPy
```bash
pip install sympy
