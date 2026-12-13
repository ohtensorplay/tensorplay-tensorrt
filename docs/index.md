# tensorplay-tensorrt

NVIDIA TensorRT compiler backend for TensorPlay. Installing the package
registers a backend in the `tensorplay_compiler_backends` entry-point group, so
the name `tensorrt` becomes available to the TensorPlay compiler:

This manual is also published at <https://www.tensorplay.cn/docs/backends/tensorrt/>,
beside the core reference.

```python
import tensorplay as tp

model = ...                                  # an inference region
optimized = tp.compile(model, backend="tensorrt")
out = optimized(x)                           # engines build on first use
```

This is a **compiler backend**, not a device backend: it does not add a device
to TensorPlay. The CUDA device and its streams come from the CUDA backend; this
package turns a captured region into a TensorRT engine and runs it there.

## What it does

- translates the canonical captured graph into TensorRT layers node by node;
- freezes constants with explicit dtypes;
- rank-aligns binary operands before the layer;
- caches engines on disk, content-addressed by graph, shapes, settings and the
  TensorRT build;
- executes by raw device pointer on TensorPlay's current stream, so CUDA
  tensors stay in device memory end to end.

## Where to go next

- [Installation](installation.md)
- [How it lowers](lowering.md)
- [Scope and options](scope.md)

Source, issues and releases live at
[ohtensorplay/tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt).
