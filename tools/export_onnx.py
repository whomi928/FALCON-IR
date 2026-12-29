"""Laptop: export the TensorRT front of both LoFTR models to models/<name>_front.onnx (needs the onnx package; the Jetson then
needs only TensorRT, which is in the base image).  Usage: FALCON_DATA=<root with models/> python tools/export_onnx.py <out models dir>"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
os.environ["FALCON_TRT"] = "0"
from falcon import matcher as MM
rm, rf = MM.load()
from falcon import trt_loftr as TR
for name, run in (("minima", rm), ("loftr_ft", rf)):
    net = [c.cell_contents for c in run.__closure__ if hasattr(c.cell_contents, "model")][0].model.eval()
    for md in net.modules():                                       # undo the fp32-island wrappers so the export sees the plain modules
        if getattr(md.forward, "_fp32", False): del md.forward
    p = f"{sys.argv[1]}/{name}_front.onnx"; TR.export(net, p); print(p, f"{os.path.getsize(p) / 2 ** 20:.1f} MB", flush=True)
