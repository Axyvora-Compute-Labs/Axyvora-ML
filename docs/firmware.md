# Firmware: models on microcontrollers

`axyvora.firmware` compiles a trained model into a small, dependency-free C99 library for a
microcontroller. The output has no heap, no runtime and no dependencies beyond `<math.h>`. The
weights are `const` arrays the linker places in flash, and two static activation buffers are the only RAM it uses.
Every build comes with a host test that proves the C computes what NumPy computes, and it can be
packed into a hashed, optionally signed `.axfw` bundle for over-the-air updates.

```mermaid
flowchart LR
    model["trained model<br/>or .axm file"] --> lower["lower to a chain<br/>Linear + activations"]
    lower --> q{"quantize?"}
    q -- "float32" --> gen["generate C99"]
    q -- "int8, per-row scales" --> gen
    gen --> files["model.h / model.c<br/>const weights, static arena"]
    gen --> test["model_test.c<br/>NumPy reference outputs"]
    gen --> manifest["manifest.json<br/>budget, SHA-256"]
    test --> verify["firmware.verify<br/>cc -Wall -Werror, run"]
    files --> bundle["firmware.bundle<br/>.axfw + HMAC"]
    bundle --> device["device / OTA server<br/>verify_bundle"]
```

## Quick start

```python
import numpy as np
import axyvora as ax

ax.manual_seed(0)
model = ax.Sequential(ax.Linear(12, 16), ax.ReLU(), ax.Linear(16, 3))
x = np.random.default_rng(0).standard_normal((4, 12)).astype(np.float32)

fw = ax.firmware.build(model, "build/fw", example_inputs=x[:1], target="cortex-m4f", quantize="int8",
                       name="sensor")
print(fw.summary())
cost = np.abs(ax.firmware.simulate(model, x, "int8", example_inputs=x[:1])
              - ax.firmware.simulate(model, x, example_inputs=x[:1])).max()   # what int8 costs, before flashing
if ax.firmware.find_compiler():
    report = ax.firmware.verify(fw)       # compiles build/fw with -Wall -Wextra -Werror and runs the test
```

The same steps from the command line, starting from an exported model:

```bash
axyvora firmware targets                                      # device classes and their budgets
axyvora firmware build model.axm -o build/fw --target cortex-m4f --quantize int8 --name sensor --verify
AXYVORA_FIRMWARE_KEY=... axyvora firmware bundle build/fw -o sensor-1.2.0.axfw --release 1.2.0
AXYVORA_FIRMWARE_KEY=... axyvora firmware check sensor-1.2.0.axfw
```

`axyvora init my-sensor --template edge` creates a complete project: synthetic accelerometer
data, training, int8 firmware, a host test and a bundle, with tests that check all of it.

## What it compiles

A *chain*: one input vector, `Linear` layers (with or without bias), and the activations `ReLU`,
`LeakyReLU`, `Tanh`, `Sigmoid`, `SiLU`, `GELU` (exact and tanh) and `Softmax` over the last axis.
`Flatten` at the start is allowed, so a `(batch, 3, 32)` sensor window works. Residual
connections, convolutions, normalisation layers and attention are rejected with an error that
names the op. Fold a `BatchNorm` into the preceding `Linear` before exporting.

## Targets and budgets

| Target | Flash for weights | RAM for activations | FPU |
|---|---|---|---|
| `cortex-m0plus` | 128 KB | 16 KB | no |
| `riscv32-imc` | 256 KB | 32 KB | no |
| `cortex-m4f` | 512 KB | 96 KB | yes |
| `cortex-m7` | 1 MB | 256 KB | yes |
| `esp32-s3` | 4 MB | 256 KB | yes |
| `host` | unlimited | unlimited | yes |

These are representative budgets for the memory left to a model on each class of device, not the
datasheet figures of one part. For your exact chip, pass
`ax.firmware.Target("my-part", "...", flash_bytes=..., ram_bytes=..., fpu=True)`.

`flash_bytes` counts the weight storage exactly: 4 bytes per float32 weight, or 1 byte per int8
weight plus a 4-byte scale per output row. `ram_bytes` is the static arena: two float buffers as
wide as the widest layer. The code adds a few kilobytes of flash that depend on your compiler and
flags. With `strict=True` (the default) a build that exceeds the budget raises `FirmwareError` after
writing the files, so you can inspect them.

## Accuracy and verification

- **int8** stores each weight row as int8 with one float scale (symmetric, per output row).
  Activations stay float32. `FirmwareBuild.quantization_error` is the largest output difference
  between the float and int8 models on the test inputs, and `firmware.simulate(..., "int8")` lets
  you measure task accuracy before anything is flashed.
- **verify** compiles `model.c` and `model_test.c` with `$CC` (or `cc`, `gcc`, `clang`) using
  `-std=c99 -O2 -Wall -Wextra -Werror`, runs them, and checks the C outputs against the NumPy
  reference within a tolerance that is recorded in `manifest.json`. The reported
  `us_per_inference` is measured on the build machine. Measure on the board for real numbers.
- On targets without an FPU, float math is emulated in software: keep models small and measure.

## Bundles

`firmware.bundle(build, "x.axfw", key=..., version="1.2.0")` writes a zip with the C sources,
header, README and manifest, plus `bundle.json`, which lists the SHA-256 of every file. With a key,
`bundle.json` is signed with HMAC-SHA256. `firmware.verify_bundle(path, key=...)` rejects modified
files, added files and bad signatures. The CLI reads the key from `$AXYVORA_FIRMWARE_KEY`, never from
its arguments. HMAC uses a shared secret, so keep the key on the build and update servers. If devices
must verify updates themselves without holding a secret, sign the bundle with an asymmetric
signature in your OTA system.

## Limits

- Chains only. Graphs with branches, convolutions or attention need a different code generator.
- One sample per call, single-threaded, not re-entrant (the arena is shared).
- Weights are embedded in the source: a 1 MB model is a large `.c` file, but compilers handle it.
