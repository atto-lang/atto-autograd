# Borrowed dense reverse-mode differentiation

`src/fp64_tape.atto` uses the checked product views in
`atto-tensor/src/fp64_dense.atto`. A caller supplies the complete graph,
input prefix, final seed and all workspace. The implementation has no array
construction, growth, ownership transfer, I/O or OS dependency. The hosted
example owns the arrays. It needs allocation support and uses no std APIs.

## Tape format

Pass 1 through 8192 records of six signed integers in topological order.
A record `[op, left, right, m, k, n]` appends an m-by-n row-major result.
The input leaves occupy cells 0 through inputs minus one. Operands refer to
contiguous cells strictly before the new result. Offsets count elements.
Slices and tied inputs are intentional. The tape does not track nominal
matrix identities or infer ranks.

| op | Operation | Left span | Right span |
| --- | --- | --- | --- |
| 1 | Add a scalar to every cell | m × n | one cell |
| 2 | Matrix product | m × k | k × n |
| 3 | ReLU, zero derivative at zero | m × n | -1 |
| 4 | Stop gradient, identity forward | m × n | -1 |
| 5 | Square each cell | m × n | -1 |
| 6 | Subtract elementwise | m × n | m × n |

Use k = 0 except for products. Each dimension is between 0 and 2147483647.
Both values and grad must have exactly inputs plus the sum of all result
sizes. Each FP64 workspace is limited to 268435455 cells. Scratch must fit
the largest product input or output. The seed has exactly the final result
size. Published has exactly inputs cells. Mutable arrays must be disjoint.

The call preflights the entire graph, leaf values and seed before writing.
Numerical failure can change scratch, grad and the computed suffix of values.
The input prefix and published gradient stay unchanged on failure. On
success the published vector is the gradient of the dot product of the
final result with the seed. Each execution recomputes all intermediate
values and clears old adjoints. Accumulation follows reverse record order
and increasing cell order within an edge.

## Run the training example

Use sibling checkouts at the revisions in the dense-tape workflow.
The harness compiles a single unit from tensor kernels, tape, hosted
trainer and a generated main. The two seeds use the same numerical oracle
as atto-tensor. Seed each of the four squared residuals with 0.25 to
differentiate the batch mean. Four SGD steps update 33 parameters.

```sh
node test/fp64-tape.mjs /path/to/attoc wasm ../atto-tensor
node test/fp64-tape.mjs /path/to/attoc esm ../atto-tensor
node test/fp64-tape.mjs /path/to/atto-llvm-array llvm ../atto-tensor
```

All three targets share the checked Rust frontend. The graph is supplied
explicitly. No compiler transformation of arbitrary functions is required.
