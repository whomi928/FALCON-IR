"""Run inside the team image on the Jetson (see README): builds the TensorRT engines exactly as serve start-up does, prints the
[trt] lines (build time, check against torch, in use or fallback), then times LoFTR with the engine against plain torch on a
512 x 640 pair, and prints the GPU memory used.  Needs /data/models only.
docker run --rm --runtime nvidia --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp \
  -v <pkg>/code:/data/code:ro -v <pkg>/models:/data/models:ro -v <pkg>/tools:/data/tools:ro --entrypoint python3 falcon:trt /data/tools/trt_selftest.py"""
import sys, time
sys.path.insert(0, "/data/code")
import torch
from falcon import matcher as MM
from falcon import trt_loftr as TR

t = time.time(); rm, rf = MM.load(); print(f"load + engine builds {time.time() - t:.0f} s", flush=True)
nets = {"minima": [c.cell_contents for c in rm.__closure__ if hasattr(c.cell_contents, "model")][0].model,
        "loftr_ft": [c.cell_contents for c in rf.__closure__ if hasattr(c.cell_contents, "model")][0].model}
g = torch.Generator().manual_seed(0); sm = lambda h, w: torch.nn.functional.avg_pool2d(torch.rand(1, 1, h + 8, w + 8, generator=g), 9, 1).cuda()
i0, i1 = sm(512, 640), sm(512, 640)
for name, net in nets.items():
    for mode in ("tensorrt", "torch"):
        if mode == "tensorrt" and not hasattr(net, "_trt"): print(f"{name}: no engine (see [trt] lines)"); continue
        fwd = (lambda d: net(d)) if mode == "tensorrt" else (lambda d: type(net).forward(net, d))
        for half in ((False, True) if mode == "torch" else (False,)):
            ts = []
            for k in range(6):
                d = dict(image0=i0, image1=i1); torch.cuda.synchronize(); t = time.time()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half): fwd(d)
                torch.cuda.synchronize(); ts.append(time.time() - t)
            print(f"{name} {mode}{' fp16' if half else ''}: {1000 * min(ts[1:]):.0f} ms per pair (best of 5 after warm-up)", flush=True)
print(f"GPU memory: peak allocated {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB, reserved {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB")
