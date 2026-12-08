import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np


class CWarpPeak(ctypes.Structure):
    _fields_ = [
        ("series_index", ctypes.c_uint32),
        ("accel", ctypes.c_double),
        ("period", ctypes.c_double),
        ("frequency", ctypes.c_double),
        ("width", ctypes.c_uint32),
        ("duty_cycle", ctypes.c_double),
        ("width_index", ctypes.c_uint32),
        ("period_index", ctypes.c_uint32),
        ("phase", ctypes.c_uint32),
        ("shift", ctypes.c_uint32),
        ("bins", ctypes.c_uint32),
        ("snr", ctypes.c_float),
    ]


class CWarpSearcherConfig(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int),
        ("nsamples", ctypes.c_size_t),
        ("tsamp", ctypes.c_double),
        ("period_min", ctypes.c_double),
        ("period_max", ctypes.c_double),
        ("bins_min", ctypes.c_size_t),
        ("bins_max", ctypes.c_size_t),
        ("min_periods", ctypes.c_size_t),
        ("duty_cycle_max", ctypes.c_double),
        ("width_trial_spacing", ctypes.c_double),
        ("series_tile_size", ctypes.c_size_t),
        ("enable_gpu_preprocess", ctypes.c_int),
        ("running_median_width_seconds", ctypes.c_double),
    ]


@dataclass
class WarpPeak:
    series_index: int
    accel: float
    period: float
    frequency: float
    width: int
    duty_cycle: float
    width_index: int
    period_index: int
    phase: int
    shift: int
    bins: int
    snr: float
    dm: float = 0.0

    @property
    def freq(self) -> float:
        return self.frequency

    @property
    def ducy(self) -> float:
        return self.duty_cycle


def _find_lib() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    env_lib = os.environ.get("WARP_GFFA_LIB")
    candidates = [
        Path(env_lib) if env_lib else None,
        pkg_dir.parent.parent / "build_native" / "libwarp_gffa.so",
        pkg_dir.parent.parent / "lib" / "libwarp_gffa.so",
        pkg_dir / "libwarp_gffa.so",
        Path("/code/warp_gffa/lib/libwarp_gffa.so"),
    ]
    for c in candidates:
        if c is not None and c.exists():
            return c
    raise FileNotFoundError("Could not locate libwarp_gffa.so")


class WarpFfaSearcher:
    def __init__(
        self,
        nsamples: int,
        tsamp: float,
        period_min: float = 0.1,
        period_max: float = 10.0,
        bins_min: int = 256,
        bins_max: int = 1024,
        min_periods: int = 2,
        duty_cycle_max: float = 0.20,
        width_trial_spacing: float = 1.5,
        series_tile_size: int = 16,
        enable_gpu_preprocess: bool = False,
        running_median_width_seconds: float = 5.0,
        device_id: int = 0,
    ):
        self.handle = None
        self.lib_path = _find_lib()
        self.lib = ctypes.CDLL(str(self.lib_path))

        self._setup_c_functions()

        self.nsamples = int(nsamples)
        self.tsamp = float(tsamp)
        self.series_tile_size = int(series_tile_size)
        self.device_id = int(device_id)

        config = CWarpSearcherConfig(
            device_id=self.device_id,
            nsamples=self.nsamples,
            tsamp=self.tsamp,
            period_min=float(period_min),
            period_max=float(period_max),
            bins_min=int(bins_min),
            bins_max=int(bins_max),
            min_periods=int(min_periods),
            duty_cycle_max=float(duty_cycle_max),
            width_trial_spacing=float(width_trial_spacing),
            series_tile_size=self.series_tile_size,
            enable_gpu_preprocess=int(enable_gpu_preprocess),
            running_median_width_seconds=float(running_median_width_seconds),
        )

        err_buf = ctypes.create_string_buffer(1024)
        self.handle = self.lib.warp_gffa_searcher_create(
            ctypes.byref(config), err_buf, ctypes.c_size_t(len(err_buf))
        )
        if not self.handle:
            raise RuntimeError(f"Failed to create WarpFfaSearcher: {err_buf.value.decode()}")

        self.current_nseries = 0
        self.current_dms = []

    def _setup_c_functions(self):
        self.lib.warp_gffa_searcher_create.argtypes = [
            ctypes.POINTER(CWarpSearcherConfig),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.warp_gffa_searcher_create.restype = ctypes.c_void_p

        self.lib.warp_gffa_searcher_destroy.argtypes = [ctypes.c_void_p]
        self.lib.warp_gffa_searcher_destroy.restype = None

        self.lib.warp_gffa_load_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.warp_gffa_load_batch.restype = ctypes.c_int

        self.supports_device_batches = hasattr(self.lib, "warp_gffa_load_batch_device")
        if self.supports_device_batches:
            self.lib.warp_gffa_load_batch_device.argtypes = self.lib.warp_gffa_load_batch.argtypes
            self.lib.warp_gffa_load_batch_device.restype = ctypes.c_int

        if hasattr(self.lib, "warp_gffa_load_batch_device_on_stream"):
            self.lib.warp_gffa_load_batch_device_on_stream.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
            self.lib.warp_gffa_load_batch_device_on_stream.restype = ctypes.c_int

        self.lib.warp_gffa_search_accel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_float,
            ctypes.POINTER(ctypes.POINTER(CWarpPeak)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.warp_gffa_search_accel.restype = ctypes.c_int

        self.lib.warp_gffa_free_peaks.argtypes = [ctypes.POINTER(CWarpPeak)]
        self.lib.warp_gffa_free_peaks.restype = None

    def load_dm_batch(
        self,
        batch_array: np.ndarray,
        dms: list = None,
        preprocess_on_gpu: bool = False,
        producer_stream=None,
    ):
        if self.handle is None:
            raise RuntimeError("Searcher handle is closed")

        if hasattr(batch_array, "__cuda_array_interface__"):
            return self.load_dm_batch_device(batch_array, dms, preprocess_on_gpu, producer_stream)

        self.current_nseries = 0
        self.current_dms = []
        batch_array = np.ascontiguousarray(batch_array, dtype=np.float32)
        if batch_array.ndim == 1:
            batch_array = batch_array.reshape(1, -1)

        nseries, nsamples = batch_array.shape
        if nsamples != self.nsamples:
            raise ValueError(f"Batch nsamples {nsamples} != configured {self.nsamples}")
        if nseries > self.series_tile_size:
            raise ValueError(f"Batch nseries {nseries} > series_tile_size {self.series_tile_size}")

        ptr = batch_array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        err_buf = ctypes.create_string_buffer(1024)

        ret = self.lib.warp_gffa_load_batch(
            self.handle,
            ptr,
            ctypes.c_size_t(nseries),
            ctypes.c_int(int(preprocess_on_gpu)),
            err_buf,
            ctypes.c_size_t(len(err_buf)),
        )
        if ret != 0:
            raise RuntimeError(f"Failed to load DM batch: {err_buf.value.decode()}")

        self.current_nseries = nseries
        self.current_dms = list(dms) if dms is not None else [0.0] * nseries

    def load_dm_batch_device(self, batch_array, dms=None, preprocess_on_gpu=False,
                             producer_stream=None):
        """Synchronously copy a CUDA array into owned GPU storage, without a host copy.

        An explicit producer_stream orders only that stream via a native event.
        Without it, preserve the legacy wait for all device producers. The C API
        completes its copy before returning, so no reference to
        the caller's buffer or stream must survive this method.
        """
        if self.handle is None:
            raise RuntimeError("Searcher handle is closed")
        self.current_nseries = 0
        self.current_dms = []
        if not self.supports_device_batches:
            raise RuntimeError("Loaded libwarp_gffa.so lacks device batch support; rebuild the library")
        if not hasattr(batch_array, "__cuda_array_interface__"):
            raise TypeError("Device batch must expose __cuda_array_interface__")

        import cupy as cp

        # Validate the producer device before asarray: CuPy may otherwise copy
        # an array from the current GPU, silently hiding a cross-device input.
        source_device = getattr(getattr(batch_array, "device", None), "id", None)
        if source_device is None:
            pointer = batch_array.__cuda_array_interface__["data"][0]
            with cp.cuda.Device(self.device_id):
                source_device = cp.cuda.runtime.pointerGetAttributes(pointer)["device"]
        if source_device != self.device_id:
            raise ValueError(f"Batch device {source_device} != configured {self.device_id}")
        with cp.cuda.Device(self.device_id):
            array = cp.asarray(batch_array)
        if array.dtype != np.dtype(np.float32) or not array.flags.c_contiguous:
            raise ValueError("Device batch must be C-contiguous float32")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise ValueError("Device batch must have one or two dimensions")
        nseries, nsamples = array.shape
        if nsamples != self.nsamples or not 0 < nseries <= self.series_tile_size:
            raise ValueError("Device batch shape does not match configured samples/tile size")
        if dms is not None and len(dms) != nseries:
            raise ValueError("DM count must match device batch nseries")

        err_buf = ctypes.create_string_buffer(1024)
        with cp.cuda.Device(self.device_id):
            ptr = ctypes.cast(int(array.data.ptr), ctypes.POINTER(ctypes.c_float))
            stream_api = getattr(self.lib, "warp_gffa_load_batch_device_on_stream", None)
            if producer_stream is not None and stream_api is not None:
                ret = stream_api(self.handle, ptr, ctypes.c_size_t(nseries),
                    ctypes.c_int(int(preprocess_on_gpu)), ctypes.c_void_p(producer_stream.ptr),
                    err_buf, ctypes.c_size_t(len(err_buf)))
            else:
                if producer_stream is None:
                    cp.cuda.runtime.deviceSynchronize()
                else:
                    producer_stream.synchronize()
                ret = self.lib.warp_gffa_load_batch_device(
                    self.handle, ptr, ctypes.c_size_t(nseries),
                    ctypes.c_int(int(preprocess_on_gpu)), err_buf, ctypes.c_size_t(len(err_buf)))
        if ret != 0:
            raise RuntimeError(f"Failed to load device DM batch: {err_buf.value.decode()}")
        self.current_nseries = nseries
        self.current_dms = list(dms) if dms is not None else [0.0] * nseries

    def search_acceleration(self, accel: float, snr_threshold: float = 6.0) -> list[WarpPeak]:
        if self.handle is None:
            raise RuntimeError("Searcher handle is closed")
        if self.current_nseries == 0:
            raise RuntimeError("No DM batch loaded")

        out_peaks_ptr = ctypes.POINTER(CWarpPeak)()
        out_count = ctypes.c_size_t(0)
        err_buf = ctypes.create_string_buffer(1024)

        ret = self.lib.warp_gffa_search_accel(
            self.handle,
            ctypes.c_double(accel),
            ctypes.c_float(snr_threshold),
            ctypes.byref(out_peaks_ptr),
            ctypes.byref(out_count),
            err_buf,
            ctypes.c_size_t(len(err_buf)),
        )
        if ret != 0:
            raise RuntimeError(f"Failed to search accel {accel}: {err_buf.value.decode()}")

        count = out_count.value
        peaks = []
        if count > 0 and out_peaks_ptr:
            raw_array = out_peaks_ptr
            for i in range(count):
                cp = raw_array[i]
                s_idx = cp.series_index
                dm_val = self.current_dms[s_idx] if s_idx < len(self.current_dms) else 0.0
                peaks.append(
                    WarpPeak(
                        series_index=int(cp.series_index),
                        accel=float(cp.accel),
                        period=float(cp.period),
                        frequency=float(cp.frequency),
                        width=int(cp.width),
                        duty_cycle=float(cp.duty_cycle),
                        width_index=int(cp.width_index),
                        period_index=int(cp.period_index),
                        phase=int(cp.phase),
                        shift=int(cp.shift),
                        bins=int(cp.bins),
                        snr=float(cp.snr),
                        dm=float(dm_val),
                    )
                )
            self.lib.warp_gffa_free_peaks(out_peaks_ptr)

        return peaks

    def close(self):
        if self.handle is not None:
            self.lib.warp_gffa_searcher_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()
