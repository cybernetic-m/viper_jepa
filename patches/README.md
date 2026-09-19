# Patches

## `libero_benchmark_init.py`

Replacement for `LIBERO/libero/libero/benchmark/__init__.py`.

PyTorch 2.6 made `torch.load` default to `weights_only=True`, which makes
LIBERO fail when it loads the pickled initial states of a task:

```
UnpicklingError: Weights only load failed
```

The patched file passes `weights_only=False` explicitly on that call. Apply it
after cloning LIBERO:

```sh
cp patches/libero_benchmark_init.py LIBERO/libero/libero/benchmark/__init__.py
```
