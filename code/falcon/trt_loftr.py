"""TensorRT for LoFTR (MINIMA and the fine-tuned one), built on the device at serve start-up (kit rule: engines built before READY,
kept under /tmp; an engine from another GPU or TensorRT version does not load).

Split: the "front" = CNN backbone of both images + position encoding + coarse transformer (the bulk of the compute, fixed graph)
goes to TensorRT; coarse matching, the fine window cut and the fine transformer stay in torch (their size depends on how many
matches there are).  For the export the linear attention's einsums are written as batched matmuls (the same sums; TensorRT's
Einsum takes at most two inputs).  The engine runs in fp16 with the attention and the layer norms kept fp32.

Safety: after the build, the engine is compared with the torch front on two test pairs (with and without masks); if any output
differs by more than TOL (relative), or the build fails or overruns the time budget, that model keeps the torch front and the
reason is printed on stderr.  FALCON_TRT=0 switches it off."""
import os, sys, time, types
import numpy as np
import torch
import torch.nn as nn

DIR = os.environ.get("FALCON_TRT_DIR", "/tmp/falcon_trt")
BUDGET = float(os.environ.get("FALCON_TRT_BUDGET", 480))       # seconds for all engine builds together
TOL = float(os.environ.get("FALCON_TRT_TOL", 0.02))             # max |trt - torch| / max |torch| per output
MIN_HW, OPT_HW, MAX_HW = (32, 32), (512, 640), (648, 648)        # image sizes (multiples of 8; matcher inputs have a 640 px long side)
T0 = time.time()


def log(s): print(f"[trt] {s}", file=sys.stderr, flush=True)


def linear_attention_mm(self, queries, keys, values, q_mask=None, kv_mask=None):
    """LinearAttention.forward with matmuls instead of einsums (export only)."""
    Q, K = self.feature_map(queries), self.feature_map(keys)
    if q_mask is not None: Q = Q * q_mask[:, :, None, None]
    if kv_mask is not None: K = K * kv_mask[:, :, None, None]; values = values * kv_mask[:, :, None, None]
    v_length = values.size(1); values = values / v_length
    KV = torch.matmul(K.permute(0, 2, 3, 1), values.permute(0, 2, 1, 3))                  # (N, H, D, V)
    Z = 1 / ((Q * K.sum(dim=1)[:, None]).sum(-1) + self.eps)                              # (N, L, H)
    out = torch.matmul(Q.permute(0, 2, 1, 3), KV).permute(0, 2, 1, 3)                     # (N, L, H, V)
    return (out * Z[..., None] * v_length).contiguous()


class Front(nn.Module):
    """Backbone + position encoding + coarse transformer of a LoFTR, images and float masks in, features out."""
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, img0, img1, m0, m1):
        n = self.net; c0, f0 = n.backbone(img0); c1, f1 = n.backbone(img1)
        c0 = n.pos_encoding(c0).flatten(2).transpose(1, 2); c1 = n.pos_encoding(c1).flatten(2).transpose(1, 2)
        c0, c1 = n.loftr_coarse(c0, c1, m0, m1)
        return c0, c1, f0, f1


def export(net, path):
    import third_party.LoFTR_minima.src.loftr.loftr_module.linear_attention as LA
    old = LA.LinearAttention.forward; LA.LinearAttention.forward = linear_attention_mm
    try:
        fr = Front(net).eval(); dv = next(net.parameters()).device; h, w = OPT_HW
        x = (torch.rand(1, 1, h, w, device=dv), torch.rand(1, 1, h, w - 64, device=dv), torch.ones(1, h * w // 64, device=dv), torch.ones(1, h * (w - 64) // 64, device=dv))
        with torch.no_grad():
            torch.onnx.export(fr, x, path, dynamo=False, opset_version=17, do_constant_folding=True, input_names=["img0", "img1", "m0", "m1"], output_names=["c0", "c1", "f0", "f1"],
                              dynamic_axes={"img0": {2: "h0", 3: "w0"}, "img1": {2: "h1", 3: "w1"}, "m0": {1: "l0"}, "m1": {1: "l1"}, "c0": {1: "l0"}, "c1": {1: "l1"},
                                            "f0": {2: "fh0", 3: "fw0"}, "f1": {2: "fh1", 3: "fw1"}})
    finally: LA.LinearAttention.forward = old


def build(onnx_path, eng_path):
    import tensorrt as trt
    lg = trt.Logger(trt.Logger.WARNING); b = trt.Builder(lg); net = b.create_network(0); ps = trt.OnnxParser(net, lg)
    if not ps.parse(open(onnx_path, "rb").read()): raise RuntimeError("; ".join(str(ps.get_error(i)) for i in range(ps.num_errors)))
    cf = b.create_builder_config(); cf.set_flag(trt.BuilderFlag.FP16); cf.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    cf.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20); cf.builder_optimization_level = int(os.environ.get("FALCON_TRT_OPT", 2))
    for i in range(net.num_layers):                                                         # attention and layer norms in fp32 (where fp16 loses precision)
        L = net.get_layer(i)
        if L.type in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT) or any(L.get_output(k).dtype not in (trt.float32, trt.float16) for k in range(L.num_outputs)): continue
        if "attention" in L.name or "norm" in L.name.lower() or L.type == trt.LayerType.NORMALIZATION:      # float layers only (shape / int tensors keep their type)
            L.precision = trt.float32
            for k in range(L.num_outputs): L.set_output_type(k, trt.float32)
    pr = b.create_optimization_profile(); (a, c), (o1, o2), (x1, x2) = MIN_HW, OPT_HW, MAX_HW
    for nm in ("img0", "img1"): pr.set_shape(nm, (1, 1, a, c), (1, 1, o1, o2), (1, 1, x1, x2))
    for nm in ("m0", "m1"): pr.set_shape(nm, (1, a * c // 64), (1, o1 * o2 // 64), (1, x1 * x2 // 64))
    cf.add_optimization_profile(pr); s = b.build_serialized_network(net, cf)
    if s is None: raise RuntimeError("build_serialized_network returned None")
    open(eng_path, "wb").write(bytes(s))
    del s, pr, cf, ps, net, b; import gc; gc.collect()                                       # release the builder's working memory now (shared with the CPU on a Jetson)


class Engine:
    def __init__(self, path):
        import tensorrt as trt
        self.trt = trt; self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING)); self.e = self.rt.deserialize_cuda_engine(open(path, "rb").read()); self.user = False
        try:                                                    # working memory from torch's allocator on each call, sized for the actual shapes (TensorRT >= 10.1)
            self.cx = self.e.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED); self.user = True
        except Exception: self.cx = self.e.create_execution_context()
        self.names = [self.e.get_tensor_name(i) for i in range(self.e.num_io_tensors)]; self.stream = torch.cuda.Stream()     # own stream (no extra syncs in enqueueV3)

    _ws = None                                                  # one working-memory buffer for both engines, grown only when a call needs more

    @classmethod
    def _workspace(cls, n):
        """FALCON_TRT_WS=1 (default): reuse one buffer (calls run one after another; record_stream keeps it from being reused while
        an engine still runs), so the matcher does not go back to cudaMalloc / NvMap for it on every call.  0: a new buffer per call."""
        if os.environ.get("FALCON_TRT_WS", "1") != "1": return torch.empty(max(n, 1), dtype=torch.uint8, device="cuda")
        if cls._ws is None or cls._ws.numel() < n: cls._ws = None; cls._ws = torch.empty(max(n, 1), dtype=torch.uint8, device="cuda")
        return cls._ws

    def __call__(self, **inp):
        T = self.trt; cx = self.cx; keep = []
        for k, v in inp.items():
            v = v.contiguous().float(); keep.append(v); cx.set_input_shape(k, tuple(v.shape)); cx.set_tensor_address(k, v.data_ptr())
        out = {}
        for k in self.names:
            if self.e.get_tensor_mode(k) != T.TensorIOMode.OUTPUT: continue
            dt = {T.float32: torch.float32, T.float16: torch.float16}[self.e.get_tensor_dtype(k)]
            out[k] = torch.empty(tuple(cx.get_tensor_shape(k)), dtype=dt, device="cuda"); cx.set_tensor_address(k, out[k].data_ptr())
        if self.user:
            n = cx.update_device_memory_size_for_shapes(); ws = self._workspace(n); keep.append(ws)
            try: cx.set_device_memory(ws.data_ptr(), n)
            except (AttributeError, TypeError): cx.device_memory = ws.data_ptr()                 # older binding
        cur = torch.cuda.current_stream(); self.stream.wait_stream(cur)                       # inputs are ready on the current stream
        if not cx.execute_async_v3(self.stream.cuda_stream): raise RuntimeError("execute_async_v3 failed")
        cur.wait_stream(self.stream)                                                            # torch work after this sees the outputs
        for t in keep: t.record_stream(self.stream)                                             # inputs / working memory are not reused before TensorRT is done
        return {k: v.float() for k, v in out.items()}


def hybrid_forward(self, data):
    """LoFTR.forward with steps 1-2 (backbone, position encoding, coarse transformer) from the TensorRT engine."""
    i0, i1 = data["image0"], data["image1"]; data.update(bs=i0.size(0), hw0_i=i0.shape[2:], hw1_i=i1.shape[2:])
    mc0 = mc1 = None
    if "mask0" in data: mc0, mc1 = data["mask0"].flatten(-2), data["mask1"].flatten(-2)
    ones = lambda im: torch.ones(1, (im.shape[2] // 8) * (im.shape[3] // 8), device=im.device)
    o = self._trt(img0=i0, img1=i1, m0=mc0.float() if mc0 is not None else ones(i0), m1=mc1.float() if mc1 is not None else ones(i1))
    c0, c1, f0, f1 = o["c0"], o["c1"], o["f0"], o["f1"]
    data.update(hw0_c=(i0.shape[2] // 8, i0.shape[3] // 8), hw1_c=(i1.shape[2] // 8, i1.shape[3] // 8), hw0_f=f0.shape[2:], hw1_f=f1.shape[2:])
    self.coarse_matching(c0, c1, data, mask_c0=mc0, mask_c1=mc1)
    u0, u1 = self.fine_preprocess(f0, f1, c0, c1, data)
    if u0.size(0) != 0: u0, u1 = self.loftr_fine(u0, u1)
    self.fine_matching(u0, u1, data)


def check(net, eng):
    """Max relative difference engine vs torch front over two pairs (unmasked; masked), per output."""
    fr = Front(net).eval(); dv = next(net.parameters()).device; g = torch.Generator(device="cpu").manual_seed(0); worst = 0.0
    for (h0, w0), (h1, w1), masked in (((480, 640), (512, 640), False), ((640, 352), (640, 448), True)):
        sm = lambda h, w: torch.nn.functional.avg_pool2d(torch.rand(1, 1, h + 8, w + 8, generator=g), 9, 1).to(dv)        # smooth texture, not white noise
        i0, i1 = sm(h0, w0), sm(h1, w1); m0, m1 = torch.ones(1, h0 * w0 // 64, device=dv), torch.ones(1, h1 * w1 // 64, device=dv)
        if masked: m0[:, : m0.shape[1] // 4] = 0; m1[:, -m1.shape[1] // 5:] = 0
        with torch.no_grad(): ref = fr(i0, i1, m0, m1)
        out = eng(img0=i0, img1=i1, m0=m0, m1=m1)
        for k, r in zip(("c0", "c1", "f0", "f1"), ref):
            worst = max(worst, float((out[k] - r.float()).abs().max() / r.float().abs().max().clamp(min=1e-6)))
    return worst


def install(net, name):
    """Export, build, check and patch net (a LoFTR nn.Module) in place.  -> True if the engine is in use."""
    if os.environ.get("FALCON_TRT", "1") != "1": return False
    if not torch.cuda.is_available(): log(f"{name}: no CUDA, torch front"); return False
    if time.time() - T0 > BUDGET: log(f"{name}: time budget used up, torch front"); return False
    os.makedirs(DIR, exist_ok=True); op, ep = f"{DIR}/{name}.onnx", f"{DIR}/{name}.engine"; t = time.time()
    try:
        import tensorrt  # noqa: F401
        if not os.path.exists(ep):
            from . import config as C
            shipped = f"{C.MODELS}/{name}_front.onnx"                               # exported on the laptop (tools/export_onnx.py): no onnx package needed here
            if os.path.exists(shipped): op = shipped
            else: export(net, op); log(f"{name}: onnx exported here in {time.time() - t:.0f} s")
            import gc; gc.collect(); torch.cuda.empty_cache()                       # hand torch's cached blocks back: on a Jetson the builder sees only truly free memory
            free, tot = torch.cuda.mem_get_info(); log(f"{name}: building, CUDA reports {free / 2 ** 30:.2f} of {tot / 2 ** 30:.2f} GB free")
            build(op, ep); gc.collect(); torch.cuda.empty_cache(); log(f"{name}: engine {os.path.getsize(ep) / 2 ** 20:.0f} MB from {os.path.basename(op)}, {time.time() - t:.0f} s so far")
            if op != shipped: os.remove(op)
        eng = Engine(ep); d = check(net, eng)
        if not np.isfinite(d) or d > TOL: log(f"{name}: engine differs from torch by {d:.4f} (> {TOL}), torch front"); return False
        net._trt = eng; net.forward = types.MethodType(hybrid_forward, net); log(f"{name}: TensorRT front in use (max rel. diff {d:.4f}, {time.time() - t:.0f} s)"); return True
    except Exception as e:
        log(f"{name}: {e!r}, torch front"); return False
