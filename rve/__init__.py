"""The engine for Python. Build it first: cmake -B build && cmake --build build"""

import ctypes as c
from pathlib import Path

import numpy as np

_BYTES, _FLOATS, _INT = c.POINTER(c.c_uint8), c.POINTER(c.c_float), c.POINTER(c.c_int)
_PROTOTYPES = {
    "rve_error": (c.c_char_p, []),
    "rve_processor": (c.c_char_p, []),
    "rve_quantize": (c.c_void_p, [c.c_char_p, c.c_size_t, _FLOATS, c.c_int, c.POINTER(c.c_size_t)]),
    "rve_free": (None, [c.c_void_p]),
    "rve_open": (c.c_void_p, [c.c_char_p, c.c_size_t, *[c.c_int] * 5]),
    "rve_close": (None, [c.c_void_p]),
    "rve_input_size": (None, [c.c_void_p, _INT, _INT, _INT]),
    "rve_run": (c.c_int, [c.c_void_p, _BYTES]),
    "rve_output_count": (c.c_int, [c.c_void_p]),
    "rve_output": (_FLOATS, [c.c_void_p, c.c_int, _INT, _INT, _INT]),
    "rve_memory": (c.c_size_t, [c.c_void_p, c.c_int]),
    "rve_memory_plan": (c.c_int, [c.c_void_p, c.POINTER(c.c_double), c.c_int]),
    "rve_step_count": (c.c_int, [c.c_void_p]),
    "rve_activity": (c.c_int, [c.c_void_p, c.c_int, _FLOATS, _INT, _INT]),
    "rve_place_photo": (c.c_float, [c.c_void_p, _BYTES, c.c_int, c.c_int, _BYTES]),
    "rve_find_boxes": (c.c_int, [c.c_void_p, c.c_float, c.c_float, c.c_float, _FLOATS, c.c_int]),
}


def _open_library(path):
    library = c.CDLL(str(path))
    for name, (answer, arguments) in _PROTOTYPES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = answer, arguments
    return library


_library = _open_library(Path(__file__).parent.parent / "build" / "librve.so")
PROCESSOR = _library.rve_processor().decode()


def _pointer(array, kind=_BYTES):
    return array.ctypes.data_as(kind)


def _fail():
    raise RuntimeError(_library.rve_error().decode())


def quantize(onnx, examples):
    """The bytes of a model file. `examples` are images of floats: count, height, width,
    channels."""
    examples = np.ascontiguousarray(examples, np.float32)
    size = c.c_size_t()
    memory = _library.rve_quantize(
        onnx, len(onnx), _pointer(examples, _FLOATS), len(examples), c.byref(size)
    )
    if not memory:
        _fail()
    try:
        return c.string_at(memory, size.value)
    finally:
        _library.rve_free(memory)


class Engine:
    """Runs a model file. `size` is the height and width of the input, in multiples of 32."""

    def __init__(self, model, size=(0, 0), threads=1, share=True, portable=False):
        self._engine = _library.rve_open(model, len(model), *size, threads, share, portable)
        if not self._engine:
            _fail()
        self.shape = self._shape_from(_library.rve_input_size)

    def __del__(self):
        if getattr(self, "_engine", None):
            _library.rve_close(self._engine)

    def _shape_from(self, function, *arguments):
        sizes = [c.c_int() for _ in range(3)]
        function(self._engine, *arguments, *map(c.byref, sizes))
        return tuple(size.value for size in sizes)

    def _checked(self, image):
        image = np.ascontiguousarray(image, np.uint8)
        if image.shape != self.shape:
            raise ValueError(f"the image is {image.shape}, and the network needs {self.shape}")
        return _pointer(image)

    def run(self, image):
        if _library.rve_run(self._engine, self._checked(image)) < 0:
            _fail()
        return self.outputs()

    def outputs(self):
        def one(index):
            sizes = [c.c_int() for _ in range(3)]
            values = _library.rve_output(self._engine, index, *map(c.byref, sizes))
            return np.ctypeslib.as_array(values, [size.value for size in sizes]).copy()

        return [one(index) for index in range(_library.rve_output_count(self._engine))]

    def memory(self, shared=True):
        return _library.rve_memory(self._engine, shared)

    def memory_plan(self, room=2000):
        """One row for each block of memory: offset, size, first step and last step that need it."""
        blocks = np.empty((room, 4))
        count = _library.rve_memory_plan(
            self._engine, _pointer(blocks, c.POINTER(c.c_double)), room
        )
        return blocks[:count].astype(int)

    def step_count(self):
        return _library.rve_step_count(self._engine)

    def activity(self, step):
        """How strongly each pixel reacts after a step. The engine must not share memory."""
        height, width = c.c_int(), c.c_int()
        sizes = c.byref(height), c.byref(width)
        if _library.rve_activity(self._engine, step, None, *sizes) < 0:
            _fail()
        activity = np.empty((height.value, width.value), np.float32)
        if _library.rve_activity(self._engine, step, _pointer(activity, _FLOATS), *sizes) < 0:
            _fail()
        return activity

    def place(self, photo):
        """A photo of red, green and blue on the input of the network, and how much smaller it
        got."""
        height, width, _ = photo.shape
        with_spare = np.dstack([photo, np.zeros((height, width), np.uint8)]).copy()
        image = np.empty(self.shape, np.uint8)
        scale = _library.rve_place_photo(
            self._engine, _pointer(with_spare), width, height, _pointer(image)
        )
        return image, scale

    def boxes(self, scale, least_score=0.3, most_overlap=0.45, room=8000):
        """One row for each object: left, top, right, bottom, score, kind."""
        boxes = np.empty((room, 6), np.float32)
        count = _library.rve_find_boxes(
            self._engine, scale, least_score, most_overlap, _pointer(boxes, _FLOATS), room
        )
        return boxes[:count]
