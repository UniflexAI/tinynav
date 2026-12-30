# Optional INT8 SuperPoint

The existing FP16 engine, `make all` and model I/O stay unchanged. INT8 requires two explicit steps. Calibrate once with representative grayscale camera frames and build a separate plan on each target GPU.

## Export on a workstation

Fetch the original LFS model, then choose a directory containing PNG, JPEG, BMP or PGM frames. Up to 96 files are sampled uniformly in sorted filename order. Keep evaluation frames separate.

```sh
git lfs pull --include="tinynav/models/superpoint_fp16_dynamic.onnx"
make -C tinynav/models superpoint-int8-onnx \
    PYTHON="$(command -v python)" SUPERPOINT_CALIB_DIR=/path/to/calibration
```

Use a separate Python environment. The tested export used NumPy 1.26.4, ONNX 1.17.0, onnxruntime 1.20.1, opencv-python-headless 4.11.0.86 and PyTorch 2.6.0+cu124 on Python 3.10. No changes to runtime dependencies are required. The exporter checks the source hash because its graph rewrites are specific to this export.

Calibration uses per-channel weight scales and sampled activation ranges. The default 650 refinement steps match detector and descriptor responses from the original weights on augmented calibration crops. Set `SUPERPOINT_STEPS=0` to skip PyTorch and use only post-training calibration. Validate that variant independently.

## Build and select on the target

Copy `tinynav/models/superpoint_int8.onnx` to the same relative path on the target. Run the following inside the TinyNav environment with TensorRT Python bindings.

```sh
make -C tinynav/models superpoint-int8 PYTHON="$(command -v python3)"
export TINYNAV_SUPERPOINT_PRECISION=int8
```

Start the desired TinyNav processes with that environment. The default constructor looks for `/tinynav/tinynav/models/superpoint_int8_<arch>.plan` and fails explicitly if missing. An explicit `SuperPointTRT(engine_path)` always wins. To roll back, unset `TINYNAV_SUPERPOINT_PRECISION` and restart those processes. Rebuild the plan after changing GPU or TensorRT version.

TensorRT 10 keeps the normal dynamic image profile. The builder specializes TensorRT 8 to the 320x424 input used by the wrapper because 8.5.2 produced out-of-bounds points at some smaller dynamic shapes. The JetPack 5 benchmark exercises the engine with mapped memory and TensorRT 8 bindings. TinyNav's current Python runtime uses TensorRT 10 APIs.

## Check the result

Run `python -m unittest discover -s tests -p test_superpoint_int8.py` from the checkout root with the LFS model and ONNX Runtime installed. The engine-selection check also needs the normal TinyNav Python imports.

On one AGX Orin with TensorRT 8.5.2.2, batch-one SuperPoint CUDA graph p50 fell from 2.235 to 1.888 ms. Across 160 held-out stereo pairs, the same desktop FP16 LightGlue matcher gave 95.97% vs 95.99% stereo consistency and 86.64% vs 86.30% agreement on known warps at 3 px. Synthetic noise can produce extra detections. Test your camera and scene before deploying.

See the [pinned benchmark and reproduction instructions](https://github.com/caeser-liu/tinynav/tree/11796b576da28a274aa52309480e000096373ac5/benchmarks/superpoint_int8) for timing boundaries, per-pair counts, model hashes, and limitations. These are model-level measurements on a single recording. Navigation accuracy was not evaluated.
