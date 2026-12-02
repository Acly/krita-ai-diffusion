import ctypes as c
from ctypes import wintypes as w

from .dictation import WaveFormat, WaveHeader


class PreviewAudio:
    rate = 48000
    alignment = 4
    byte_rate = rate * alignment

    def __init__(self):
        self._api = c.WinDLL("winmm")
        self._handle = w.HANDLE()
        self._buffers: list[tuple[WaveHeader, object]] = []
        fmt = WaveFormat(1, 2, self.rate, self.byte_rate, self.alignment, 16, 0)
        self._check(
            self._api.waveOutOpen(
                c.byref(self._handle),
                w.UINT(0xFFFFFFFF),
                c.byref(fmt),
                c.c_size_t(0),
                c.c_size_t(0),
                w.DWORD(0),
            )
        )

    @staticmethod
    def _check(result: int):
        if result:
            raise RuntimeError(f"Windows audio error {result}")

    def volume(self, percent: int):
        level = percent * 65535 // 100
        self._check(self._api.waveOutSetVolume(self._handle, w.DWORD(level | level << 16)))

    def write(self, data: bytes):
        self.reap()
        buffer = c.create_string_buffer(data)
        header = WaveHeader(c.addressof(buffer), len(data))
        self._check(self._api.waveOutPrepareHeader(self._handle, c.byref(header), c.sizeof(header)))
        result = self._api.waveOutWrite(self._handle, c.byref(header), c.sizeof(header))
        if result:
            self._api.waveOutUnprepareHeader(self._handle, c.byref(header), c.sizeof(header))
            self._check(result)
        self._buffers.append((header, buffer))

    def reap(self):
        while self._buffers and self._buffers[0][0].flags & 1:
            header, _buffer = self._buffers[0]
            self._check(
                self._api.waveOutUnprepareHeader(self._handle, c.byref(header), c.sizeof(header))
            )
            self._buffers.pop(0)
        return bool(self._buffers)

    def position(self):
        # MMTIME has an 8-byte union. Ask for samples and also accept milliseconds or bytes.
        info = (w.DWORD * 3)(2, 0, 0)
        self._check(self._api.waveOutGetPosition(self._handle, c.byref(info), c.sizeof(info)))
        return info[1] / {1: 1000, 2: self.rate, 4: self.byte_rate}.get(info[0], self.rate)

    def close(self):
        self._api.waveOutReset(self._handle)
        self.reap()
        self._check(self._api.waveOutClose(self._handle))
