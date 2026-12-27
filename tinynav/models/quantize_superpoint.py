"""Build an explicit-Q/DQ copy of TinyNav's SuperPoint model on a workstation."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper


# The rewrites below depend on this export, including its NMS and descriptor heads.
SOURCE_SHA256 = "dca1b6620d731a97f42b6c7f68e693de24e693cc9d126ccb5b0d19d52ff9891a"
TRUNK = ("1a", "1b", "2a", "2b", "3a", "3b", "4a", "4b")
QUANTIZED = (*TRUNK, "Pa", "Da")


def frames(folder, limit=96):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".pgm", ".bmp"})
    if not paths:
        raise ValueError(f"No calibration images in {folder}")
    images = []
    for i in np.linspace(0, len(paths) - 1, min(len(paths), limit), dtype=int):
        gray = cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot decode {paths[i]}")
        images.append(cv2.resize(gray, (424, 320)))
    return np.stack(images)[:, None]


def activation_stats(model, images):
    import onnxruntime as ort

    sources = {n.input[1].split(".")[0][4:]: n.input[0] for n in model.graph.node if n.op_type == "Conv"}
    # The detector and descriptor share their last input. Skip the second copy.
    keys = [k for k in sources if k != "Da"]
    probe = onnx.utils.Extractor(model).extract_model(["image"], [sources[k] for k in keys])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    session = ort.InferenceSession(probe.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(168)
    peaks, samples = {k: [] for k in keys}, {k: [] for k in keys}
    for image in images:
        for k, x in zip(keys, session.run(None, {"image": image[None]})):
            x = x.reshape(x.shape[1], -1)
            idx = rng.choice(x.shape[1], min(384, x.shape[1]), replace=False)
            peaks[k].append(x.max(1))
            samples[k].append(np.ascontiguousarray(x[:, idx]))
    return {k: (np.mean(peaks[k], 0), np.hstack(samples[k])) for k in keys}


def calibrate(weights, stats):
    params = {k: v.copy() for k, v in weights.items()}
    if any(not np.isfinite(peak).all() for peak, _ in stats.values()):
        raise ValueError("Non-finite activations in the calibration set")
    for prev, k in zip(TRUNK, (*TRUNK[1:], "Pa")):
        peaks, sample = stats[k]
        # Positive channel scaling commutes with ReLU and max pooling.
        scale = np.clip((peaks / max(np.median(peaks), 1e-8)) ** .4, .125, 8)
        params[f"conv{prev}.weight"] /= scale[:, None, None, None]
        params[f"conv{prev}.bias"] /= scale
        for consumer in ("Pa", "Da") if k == "Pa" else (k,):
            params[f"conv{consumer}.weight"] *= scale[None, :, None, None]
        sample /= scale[:, None]
        bound = np.percentile(sample, 99.999)
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError(f"Degenerate calibration range at {k}")
        params[f"sp_{k}_scale"] = np.array(bound / 127, np.float32)

    # Center at byte 128 before quantizing. Pad the image before the shift and
    # compensate in the first bias, preserving all 256 levels even at the border.
    params["conv1a.bias"] += params["conv1a.weight"].sum((1, 2, 3)) * np.float32(128 / 255)
    params["sp_1a_scale"] = np.array(1 / 255, np.float32)
    for k in QUANTIZED:
        name = f"conv{k}.weight"
        w = params[name]
        step = np.maximum(np.abs(w).max((1, 2, 3)) / 127, 1e-10)
        params[name + ".scale"] = step
        if k == "1a":
            continue
        # Compensate the mean shift caused by rounding both the input and kernel.
        src = "Pa" if k == "Da" else k
        x = stats[src][1]
        delta = params[f"sp_{src}_scale"]
        xq = np.rint(x / delta).clip(-127, 127) * delta
        sw = step[:, None, None, None]
        wq = np.rint(w / sw).clip(-127, 127) * sw
        params[f"conv{k}.bias"] += w.sum((2, 3)) @ x.mean(1) - wq.sum((2, 3)) @ xq.mean(1)
    return params


def refine(reference, init, images, steps):
    """Optional label-free adjustment on calibration crops. Keep all quantizer scales fixed."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(741)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = torch.from_numpy(images).to(device).float() / 255
    teacher = {k: torch.from_numpy(v).to(device) for k, v in reference.items()}
    start = {k: torch.from_numpy(v).to(device) for k, v in init.items()}

    def fake_quant(x, scale):
        rounded = (x / scale).round().clamp(-128, 127) * scale
        return x + (rounded - x).detach()

    def forward(p, x, quant):
        def conv(x, k):
            name = f"conv{k}.weight"
            w = p[name]
            pad = w.shape[-1] // 2
            if quant and k == "1a":
                x = F.pad(x, (1, 1, 1, 1)) - 128 / 255
                pad = 0
            if quant and k in QUANTIZED:
                w = fake_quant(w, p[name + ".scale"][:, None, None, None])
                src = "Pa" if k == "Da" else k
                x = fake_quant(x, p[f"sp_{src}_scale"])
            out = F.conv2d(x, w, p[f"conv{k}.bias"], padding=pad)
            return F.relu(out) if k in QUANTIZED else out

        for i in ("1", "2", "3", "4"):
            x = conv(conv(x, i + "a"), i + "b")
            if i != "4":
                x = F.max_pool2d(x, 2)
        return conv(conv(x, "Pa"), "Pb"), conv(conv(x, "Da"), "Db")

    sizes = {}
    for k, v in start.items():
        if k.endswith(".bias"):
            sizes[k] = .3
        elif k.endswith(".weight"):
            step = start.get(k + ".scale")
            sizes[k] = step[:, None, None, None] * 4 if step is not None else v.abs().amax((1, 2, 3), keepdim=True) * .1
    delta = {k: torch.zeros_like(start[k], requires_grad=True) for k in sizes}
    opt = torch.optim.AdamW(delta.values(), lr=.00022)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1500, steps), eta_min=.00022 * .02)

    def params():
        return {k: x + sizes[k] * delta[k] if k in delta else x for k, x in start.items()}

    for i in range(steps):
        row = int(torch.randint(193, (1,)))
        col = int(torch.randint(265, (1,)))
        x = inputs[torch.randint(len(inputs), (5,)), :, row:row+128, col:col+160].contiguous()
        if i % 2 == 0:
            x = x.flip(3)
        if i % 4 == 1:
            x = x.flip(2)
        if i % 5 == 4:
            x = x.transpose(2, 3).contiguous()
        if i % 3:
            gain = torch.empty(len(x), 1, 1, 1).uniform_(.25, 1.65).to(device)
            offset = torch.empty(len(x), 1, 1, 1).uniform_(-.035, .035).to(device)
            if i % 5 == 0:
                x = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
            if i % 7 == 0:
                x = x + torch.randn_like(x) * .035
            x = ((x * gain + offset) * 255).round().clamp(0, 255) / 255
        with torch.no_grad():
            p, d = forward(teacher, x, False)
        q, e = forward(params(), x, True)
        # Match all cells and upweight the cells that contain features.
        y = p.softmax(1)
        fg = 1 - y[:, -1]
        kl = F.kl_div(q.log_softmax(1), y, reduction="none").sum(1)
        det = kl.mean() + (kl * fg).sum() / (fg.sum() + 1e-3)
        diff = (q[:, :-1] - q[:, -1:]) - (p[:, :-1] - p[:, -1:])
        conf = (diff.square().mean(1) * (fg + .05)).mean()
        loss = det + (1 - F.cosine_similarity(d, e, dim=1)).mean() + .015 * conf
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tuple(delta.values()), .5, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    return {k: v.detach().cpu().numpy() for k, v in params().items()}


def rewrite(model, params):
    graph = model.graph
    nodes = []
    values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    values.update(params)

    def add(op, inputs, output, **attrs):
        nodes.append(helper.make_node(op, inputs, [output], name=output + "_op", **attrs))
        return output

    def qdq(x, name, scale, **attrs):
        zero = name + "_zero"
        values[zero] = np.zeros_like(values[scale], dtype=np.int8)
        # Explicit pairs also work on TensorRT 8.5, which rejects DQ-only kernels here.
        q = add("QuantizeLinear", [x, scale, zero], name + "_q", **attrs)
        return add("DequantizeLinear", [q, scale, zero], name + "_dq", **attrs)

    shared = {}
    skip = False
    for node in graph.node:
        if node.name == "Slice_94":
            # The exporter scatters -FLT_MAX into the four borders. At every supported
            # shape, at least 512 nonnegative interior scores outrank the -1 padding.
            values["lo"] = np.array([4, 4], np.int64)
            values["hi"] = -values["lo"]
            values["axes"] = np.array([1, 2], np.int64)
            values["border"] = np.array([0, 4, 4, 0, 4, 4], np.int64)
            values["negative"] = np.array(-1, np.float32)
            inner = add("Slice", [node.input[0], "lo", "hi", "axes"], "sp_inside")
            skip = True
        if skip:
            if node.name == "ScatterND_401":
                add("Pad", [inner, "border", "negative"], node.output[0], mode="constant")
                skip = False
            continue

        if node.name == "Clip_437":
            # Only the first of the two norms uses the rescaled feature map.
            values["map_eps"] = values[node.input[1]] / np.float32(64)
            node.input[1] = "map_eps"
        if node.op_type == "Conv":
            x, w, bias = node.input
            k = w.split(".")[0][4:]
            if k == "Db":
                # Keep the FP16 sum of squares in range before L2 normalization.
                values[w] = values[w] / 64
                values[bias] = values[bias] / 64
            if k == "1a":
                values["padding"] = np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64)
                values["offset"] = np.array(128 / 255, np.float32)
                x = add("Pad", [x, "padding"], "sp_padded")
                x = add("Sub", [x, "offset"], "sp_shifted")
                next(a for a in node.attribute if a.name == "pads").ints[:] = [0] * 4
            if k in QUANTIZED:
                if x not in shared:
                    shared[x] = qdq(x, "sp_" + k, f"sp_{k}_scale")
                node.input[0] = shared[x]
                scale = values[w + ".scale"][:, None, None, None]
                values[w] = np.rint(values[w] / scale).clip(-128, 127) * scale
                node.input[1] = qdq(w, w, w + ".scale", axis=0)
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    used = {k for n in nodes for k in n.input}
    del graph.initializer[:]
    for k, v in values.items():
        if k in used:
            if not np.isfinite(v).all():
                raise ValueError(f"Non-finite initializer {k}")
            graph.initializer.append(numpy_helper.from_array(np.asarray(v), k))
    for info in list(graph.value_info):
        if info.name not in used:
            graph.value_info.remove(info)
    onnx.checker.check_model(model, full_check=True)
    return model


def export(src, folder, out, steps):
    if src.resolve() == out.resolve():
        raise ValueError("Choose a separate output path")
    if steps < 0:
        raise ValueError("Expected a nonnegative number of steps")
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected TinyNav's superpoint_fp16_dynamic.onnx. Check Git LFS and model revision.")
    model = onnx.load_from_string(raw)
    images = frames(folder)
    weights = {t.name: numpy_helper.to_array(t).copy() for t in model.graph.initializer if t.name.startswith("conv")}
    params = calibrate(weights, activation_stats(model, images))
    if steps:
        params = refine(weights, params, images, steps)
    result = rewrite(model, params)
    onnx.save(result, out)
    print(f"Saved {out} using {len(images)} calibration images and {steps} refinement steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=650, help="Set to 0 to skip PyTorch refinement")
    args = parser.parse_args()
    export(args.source, args.images, args.output, args.steps)
