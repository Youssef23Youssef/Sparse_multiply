# sparse_multiply — Solution Documentation

## Overview

`sparse_multiply` computes the matrix-vector product **y = A · x** for a sparse row-major matrix `A`, while simultaneously extracting `A` into **Compressed Sparse Row (CSR)** format. All memory is caller-provided; the function performs **zero dynamic allocation**.

---

## Function Signature

```c
void sparse_multiply(
    int rows,          // Number of rows in A
    int cols,          // Number of columns in A
    const double* A,   // Input matrix (row-major, size: rows × cols)
    const double* x,   // Input vector (size: cols)
    int* out_nnz,      // OUTPUT: total number of non-zero elements found
    double* values,    // OUTPUT: CSR non-zero values     (caller buffer, size ≥ rows×cols)
    int* col_indices,  // OUTPUT: CSR column indices       (caller buffer, size ≥ rows×cols)
    int* row_ptrs,     // OUTPUT: CSR row pointer offsets  (caller buffer, size ≥ rows+1)
    double* y          // OUTPUT: result vector            (caller buffer, size: rows)
);
```

---

## CSR Format — Quick Primer

Compressed Sparse Row stores only the non-zero elements of a matrix using three arrays:

| Array         | Length     | Meaning                                          |
|---------------|------------|--------------------------------------------------|
| `values`      | `nnz`      | The non-zero values, left-to-right, top-to-bottom |
| `col_indices` | `nnz`      | The column index of each value in `values`        |
| `row_ptrs`    | `rows + 1` | `row_ptrs[i]` = start index in `values` for row `i`; `row_ptrs[rows]` = total `nnz` (sentinel) |

Row `i`'s non-zeros span `values[row_ptrs[i] .. row_ptrs[i+1])`.

---

## Algorithm

The implementation uses a **single fused pass** over `A`: CSR extraction and the dot product are computed together, avoiding a second scan of the matrix.

```
for each row i:
    record row_ptrs[i] = current nnz count
    initialize sum = 0.0
    for each column j:
        if A[i][j] != 0:
            store value and column index into CSR buffers
            accumulate sum += A[i][j] * x[j]   ← fused with extraction
    write y[i] = sum
record row_ptrs[rows] = total nnz   ← sentinel
write *out_nnz = total nnz
```

### Why fuse?

A naive two-phase approach reads `A` once to build CSR, then reads `values[]` again to compute `y`. The fused approach:

- Reads `A` **exactly once**
- Never writes `values[]` only to immediately re-read it
- Keeps `val` and `x[j]` in registers during the multiply
- Reduces memory bandwidth — the dominant cost in sparse linear algebra

---

## Complexity

| Metric | Value |
|--------|-------|
| Time | O(rows × cols) — every element examined once |
| Extra memory | O(1) — no allocations; all buffers are caller-provided |
| Matrix reads | **1×** (fused pass) |

---

## Strategy Selection by Density

The optimal approach depends on matrix density (fraction of non-zeros):

| Density | Best Strategy | Reason |
|---------|--------------|--------|
| < 10%   | CSR-first, reuse across many `x` | Pay extraction cost once; amortise over multiple multiplies |
| 10–40%  | **Fused one-pass** ← this implementation | One scan, CSR available to caller, minimal bandwidth |
| > 50%   | Dense no-branch loop | Branching on `!= 0.0` costs more than multiplying zeros; SIMD-friendly |

This challenge uses densities in the **0.05–0.40** range, making the fused one-pass approach the right choice.

---

## Constraints

- **No dynamic memory allocation** — `malloc`, `calloc`, `realloc`, and `free` are never called inside the function.
- **No side effects** — only the caller-provided output buffers are written.
- **Numerical tolerance** — results are validated against a reference dense multiply with a mixed absolute/relative tolerance of `1e-7 + 1e-7 × |y_ref[i]|`.

---

## Test Results

Validated over **100 randomised iterations** across varying matrix dimensions (5–45 rows/cols) and densities (0.05–0.40):

```
All tests passed! (100/100 iterations passed)
Max error across all iterations: 0.00e+00
```
