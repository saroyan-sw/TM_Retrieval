# Vendor SDK files (local only)

The Meadowlark Blink Plus 1.1.4.870 PCIe SDK files are ignored by Git. The
installed `C:\Program Files\Meadowlark Optics\Blink Plus` has no `SDK` folder,
so copy these files from the SDK installer (or the lab PC's
`Desktop\tm_engineering\vendor\meadowlark_pcie_870`) into
`vendor/meadowlark_pcie_870/`:

- `Blink_C_wrapper.dll` (path set in `configs/hardware/*.json`)
- `Blink_SDK.dll`, `ImageGen.dll`, `vcruntime140.dll` (loaded as dependencies)
- `Blink_C_wrapper.h` (reference for the ctypes signatures in `src/tmbench/acquisition/slm.py`)

The SLM LUT is read from the Blink Plus install
(`LUT Files\slm6914_at532.lut`). The camera needs the Alkeria SDK's `alkusb3`
Python package, which is built for Python 3.11 only.
