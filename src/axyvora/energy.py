"""Energy and carbon accounting for training and inference.

::

    with ax.energy.track(carbon_intensity=350) as t:     # gCO2e per kWh of your grid
        trainer.fit(data, epochs=10)
    print(t.report())    # {"energy_kwh", "co2e_kg", "method", "duration_s", "cpu_seconds", ...}

    trainer = ax.Trainer(..., callbacks=[ax.energy.EnergyCallback()])   # per-epoch energy in the history

**Measured** where the hardware exposes counters:

* ``rapl`` — Linux Intel/AMD RAPL package energy counters (``/sys/class/powercap/*/energy_uj``,
  readable without root on most distributions; wrap-around handled);
* ``nvml`` — NVIDIA GPUs through ``pynvml`` (``nvmlDeviceGetTotalEnergyConsumption``, Volta+).

**Estimated** otherwise (``method == "estimate"``, e.g. on macOS, whose power counters need
root): energy = this process's CPU seconds × ``watts_per_core`` (default 10 W, a typical
per-core active power; set your own). Estimates are labelled as such in every report — do not
present them as measurements.

Carbon: kWh × ``carbon_intensity`` (gCO2e/kWh). The default, 475 g/kWh, is an approximate
global average grid intensity; use your region's or provider's figure.
"""

from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["track", "EnergyTracker", "EnergyCallback", "available_sources", "DEFAULT_CARBON_INTENSITY"]

DEFAULT_CARBON_INTENSITY = 475.0  # gCO2e/kWh, approximate global average; override per region


def _rapl_files() -> list[tuple[str, int]]:
    out = []
    for d in glob.glob("/sys/class/powercap/intel-rapl:*"):
        if d.count(":") != 1:  # top-level packages only (sub-zones are included in them)
            continue
        e, m = os.path.join(d, "energy_uj"), os.path.join(d, "max_energy_range_uj")
        try:
            with open(e) as f:
                f.read()
            with open(m) as f:
                mx = int(f.read())
            out.append((e, mx))
        except OSError:
            continue
    return out


def _nvml_handles() -> list:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        hs = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        for h in hs:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # raises on unsupported GPUs
        return hs
    except Exception:  # noqa: BLE001 - no NVIDIA GPU / driver / pynvml: not a source
        return []


def available_sources() -> dict:
    """Which energy counters can be read on this machine."""
    return {"rapl": len(_rapl_files()), "nvml": len(_nvml_handles())}


@dataclass
class EnergyTracker:
    carbon_intensity: float = DEFAULT_CARBON_INTENSITY
    watts_per_core: float = 10.0
    sources: Optional[list] = None  # restrict to ["rapl", "nvml", "estimate"]
    method: str = ""
    energy_j: float = 0.0
    duration_s: float = 0.0
    cpu_seconds: float = 0.0
    parts: dict = field(default_factory=dict)

    def start(self) -> "EnergyTracker":
        allowed = set(("rapl", "nvml", "estimate") if self.sources is None else self.sources)
        self._rapl = _rapl_files() if "rapl" in allowed else []
        self._nvml = _nvml_handles() if "nvml" in allowed else []
        self._t0 = time.perf_counter()
        self._cpu0 = time.process_time()
        self._rapl0 = [self._read(f) for f, _ in self._rapl]
        self._nvml0 = [self._nvml_mj(h) for h in self._nvml]
        return self

    @staticmethod
    def _read(path: str) -> int:
        with open(path) as f:
            return int(f.read())

    @staticmethod
    def _nvml_mj(h: Any) -> int:  # pragma: no cover - needs an NVIDIA GPU
        import pynvml  # type: ignore

        return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h))

    def stop(self) -> "EnergyTracker":
        self.duration_s = time.perf_counter() - self._t0
        self.cpu_seconds = time.process_time() - self._cpu0
        methods = []
        self.parts = {}
        if self._rapl:
            j = 0.0
            for (path, mx), e0 in zip(self._rapl, self._rapl0):
                e1 = self._read(path)
                j += ((e1 - e0) % (mx + 1)) / 1e6  # counter wrap-around
            self.parts["cpu_rapl_j"] = j
            methods.append("rapl")
        if self._nvml:  # pragma: no cover - needs an NVIDIA GPU
            j = sum((self._nvml_mj(h) - e0) / 1e3 for h, e0 in zip(self._nvml, self._nvml0))
            self.parts["gpu_nvml_j"] = j
            methods.append("nvml")
        if not self._rapl:
            allowed = set(("rapl", "nvml", "estimate") if self.sources is None else self.sources)
            if "estimate" in allowed:
                self.parts["cpu_estimate_j"] = self.cpu_seconds * self.watts_per_core
                methods.append("estimate")
        self.energy_j = float(sum(self.parts.values()))
        self.method = "+".join(methods) if methods else "none"
        return self

    @property
    def energy_kwh(self) -> float:
        return self.energy_j / 3.6e6

    @property
    def co2e_kg(self) -> float:
        return self.energy_kwh * self.carbon_intensity / 1000.0

    @property
    def measured(self) -> bool:
        return self.method != "none" and "estimate" not in self.method

    def report(self) -> dict:
        return {"energy_j": self.energy_j, "energy_kwh": self.energy_kwh, "co2e_kg": self.co2e_kg,
                "carbon_intensity_g_per_kwh": self.carbon_intensity, "method": self.method,
                "measured": self.measured, "duration_s": self.duration_s, "cpu_seconds": self.cpu_seconds,
                "average_power_w": self.energy_j / self.duration_s if self.duration_s else 0.0, "parts": self.parts}

    def __enter__(self) -> "EnergyTracker":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def track(**kwargs: Any) -> EnergyTracker:
    """Context manager measuring the energy and carbon of the enclosed code (see module docstring)."""
    return EnergyTracker(**kwargs)


try:
    from .train import Callback as _Callback
except ImportError:  # pragma: no cover - runtime-only package has no Trainer
    _Callback = object  # type: ignore[assignment,misc]


class EnergyCallback(_Callback):  # type: ignore[misc,valid-type]
    """Adds ``energy_kwh``, ``co2e_kg`` (and the method) to every epoch's logs; ``total`` sums the run."""

    def __init__(self, **tracker_kwargs: Any) -> None:
        self.kwargs = tracker_kwargs
        self.total = {"energy_kwh": 0.0, "co2e_kg": 0.0}
        self.method = ""

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        self._t = EnergyTracker(**self.kwargs).start()

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict) -> None:
        t = self._t.stop()
        logs["energy_kwh"], logs["co2e_kg"] = t.energy_kwh, t.co2e_kg
        hist = getattr(getattr(trainer, "history", None), "history", None)
        if isinstance(hist, dict):  # History has already recorded this epoch's logs: add ours
            hist.setdefault("energy_kwh", []).append(t.energy_kwh)
            hist.setdefault("co2e_kg", []).append(t.co2e_kg)
        self.total["energy_kwh"] += t.energy_kwh
        self.total["co2e_kg"] += t.co2e_kg
        self.method = t.method
