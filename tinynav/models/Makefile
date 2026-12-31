# =========================
# Simple TensorRT Makefile
# =========================
# Usage:
#   make            # build all engines
#   make dinov2     # build one engine
#   make clean      # remove generated .plan

.DELETE_ON_ERROR:

ARCH      := $(shell uname -m)
TRTEXEC   ?= trtexec
PYTHON    ?= $(or $(wildcard ../../.venv/bin/python),$(wildcard /opt/venv/bin/python),python3)
PRECISION ?= int8
SUPERPOINT_PRECISION ?= $(PRECISION)
LIGHTGLUE_PRECISION  ?= $(PRECISION)
RETINIFY_PRECISION   ?= $(PRECISION)
SIGLIP_IMAGE_SHAPES ?=
SIGLIP_TEXT_SHAPES ?=

DINO_ONNX        := dinov2_base_224x224_fp16.onnx
SUPERPOINT_ONNX  := superpoint_fp16_dynamic.onnx
LIGHTGLUE_ONNX   := lightglue_fp16.onnx
RETINIFY_ONNX    := retinify_0_1_5_dynamic.onnx
FOUNDATION_STEREO_ONNX := foundation_stereo_11-33-40_256x320_4.onnx
SIGLIP_IMAGE_ONNX := siglip_vit_b_16_webli_image_fp16.onnx
SIGLIP_TEXT_ONNX  := siglip_vit_b_16_webli_text_fp16.onnx


DINO_ENGINE       := $(basename $(DINO_ONNX))_$(ARCH).plan
LIGHTGLUE_ENGINE  := $(basename $(LIGHTGLUE_ONNX))_$(ARCH).plan

# One plan each per model:
# - SuperPoint: dynamic engine covering RealSense + Looper.
# - Retinify: one profile, min/max shapes for RealSense (480x848) and Looper (640x544).
SUPERPOINT_ENGINE := $(basename $(SUPERPOINT_ONNX))_$(ARCH).plan
RETINIFY_ENGINE   := $(basename $(RETINIFY_ONNX))_$(ARCH).plan
SUPERPOINT_CALIB  := superpoint_int8_$(ARCH).calib
RETINIFY_CALIB    := retinify_int8_$(ARCH).calib
FOUNDATION_STEREO_ENGINE := $(basename $(FOUNDATION_STEREO_ONNX))_$(ARCH).plan
SIGLIP_IMAGE_ENGINE := $(basename $(SIGLIP_IMAGE_ONNX))_$(ARCH).plan
SIGLIP_TEXT_ENGINE  := $(basename $(SIGLIP_TEXT_ONNX))_$(ARCH).plan

FLEX_DESC := flexglue_descriptor_$(ARCH).plan
FLEX_MATCH := flexglue_matcher_prescale_cuda_$(ARCH).plan

ENGINES := $(DINO_ENGINE) $(LIGHTGLUE_ENGINE) $(SUPERPOINT_ENGINE) $(RETINIFY_ENGINE) $(SIGLIP_IMAGE_ENGINE) $(SIGLIP_TEXT_ENGINE)

.PHONY: flexglue help all dinov2 superpoint lightglue retinify foundation_stereo siglip calibrate benchmark-int8 clean

help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

all: $(ENGINES) ## Build all TensorRT engines

dinov2: $(DINO_ENGINE) ## Build DINOv2 engine
superpoint: $(SUPERPOINT_ENGINE) ## Build SuperPoint engine
lightglue: $(LIGHTGLUE_ENGINE) ## Build LightGlue engine
retinify: $(RETINIFY_ENGINE) ## Build Retinify engine
foundation_stereo: $(FOUNDATION_STEREO_ENGINE) ## Build FoundationStereo engine
siglip: $(SIGLIP_IMAGE_ENGINE) $(SIGLIP_TEXT_ENGINE) ## Build SigLIP image/text engines

flexglue: $(FLEX_DESC) $(FLEX_MATCH) ## Build both FlexGlue engines

$(FLEX_DESC): flexglue_descriptor.onnx
	$(TRTEXEC) --onnx=$< --saveEngine=$@ --fp16 --skipInference --memPoolSize=workspace:1024

# CumSum is miscomputed by TensorRT 10.3 (Jetson); see patch_flexglue_matcher.py.
FLEX_MATCH_PATCHED_ONNX := flexglue_matcher_prescale_cuda_patched.onnx
.INTERMEDIATE: $(FLEX_MATCH_PATCHED_ONNX)
$(FLEX_MATCH_PATCHED_ONNX): flexglue_matcher_prescale_cuda.onnx patch_flexglue_matcher.py
	$(PYTHON) patch_flexglue_matcher.py $< $@

# FP16 attention (4096 tokens) overflows to NaN in the fused kernel and zeroes every match; run it in BF16.
$(FLEX_MATCH): $(FLEX_MATCH_PATCHED_ONNX)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ --fp16 --bf16 --precisionConstraints=obey \
	    --layerPrecisions='node_of_standard_attention_*_scaled:bf16,node_of_standard_attention_*_prob:bf16,node_of_standard_attention_*_weighted:bf16' \
	    --skipInference --memPoolSize=workspace:3072 \
	    --minShapes=kpts0:1x1x2,kpts1:1x1x2 --optShapes=kpts0:1x512x2,kpts1:1x512x2 \
	    --maxShapes=kpts0:1x2048x2,kpts1:1x2048x2

$(DINO_ENGINE): $(DINO_ONNX)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        --shapes='pixel_values':1x3x224x224 --fp16


LIGHTGLUE_QDQ_ONNX := lightglue_int8_qdq_$(ARCH).onnx
.INTERMEDIATE: $(LIGHTGLUE_QDQ_ONNX)
$(LIGHTGLUE_QDQ_ONNX): $(LIGHTGLUE_ONNX) $(SUPERPOINT_ONNX) calibrate_int8.py
	$(PYTHON) calibrate_int8.py lightglue $< $@

ifeq ($(LIGHTGLUE_PRECISION),int8)
$(LIGHTGLUE_ENGINE): $(LIGHTGLUE_QDQ_ONNX) Makefile
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        --inputIOFormats=fp32:chw,fp32:chw,fp16:chw,fp16:chw,bool:chw,bool:chw,int32:chw,int32:chw,fp32:chw \
        --precisionConstraints=prefer \
        --layerPrecisions="/backbone/self_attn.0/inner_attn/Einsum:fp16","/backbone/self_attn.0/inner_attn_1/Einsum:fp16" \
        --memPoolSize=workspace:1024 --skipInference \
        --fp16 --int8
else
$(LIGHTGLUE_ENGINE): $(LIGHTGLUE_ONNX) Makefile
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        --inputIOFormats=fp32:chw,fp32:chw,fp16:chw,fp16:chw,bool:chw,bool:chw,int32:chw,int32:chw,fp32:chw \
        --precisionConstraints=obey \
        --layerPrecisions="/backbone/self_attn.0/inner_attn/Einsum:fp16","/backbone/self_attn.0/inner_attn_1/Einsum:fp16" \
        --fp16
endif

calibrate: $(SUPERPOINT_CALIB) $(RETINIFY_CALIB) ## Generate INT8 calibration caches

$(SUPERPOINT_CALIB): $(SUPERPOINT_ONNX) calibrate_int8.py
	$(PYTHON) calibrate_int8.py superpoint $< $@

$(RETINIFY_CALIB): $(RETINIFY_ONNX) calibrate_int8.py
	$(PYTHON) calibrate_int8.py retinify $< $@

# SuperPoint: one plan, dynamic (RealSense 240x424 + Looper 320x272).
# Keep input stem (Conv_9) and final detector/descriptor heads (Conv_30, Conv_435) in FP16 under INT8 quantization.
ifeq ($(SUPERPOINT_PRECISION),int8)
$(SUPERPOINT_ENGINE): $(SUPERPOINT_ONNX) $(SUPERPOINT_CALIB) Makefile
	$(TRTEXEC) --onnx=$< --saveEngine=$@ --calib=$(SUPERPOINT_CALIB) \
        --outputIOFormats=fp32:chw,fp32:chw,fp16:chw,bool:chw \
        --minShapes=image:1x1x240x272,keypoint_threshold:1x1 \
        --optShapes=image:1x1x320x424,keypoint_threshold:1x1 \
        --maxShapes=image:1x1x320x424,keypoint_threshold:1x1 \
        --precisionConstraints=prefer \
        --layerPrecisions=Conv_9:fp16,Conv_30:fp16,Conv_435:fp16 \
        --memPoolSize=workspace:512 --skipInference \
        --fp16 --int8
else
$(SUPERPOINT_ENGINE): $(SUPERPOINT_ONNX) Makefile
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        --outputIOFormats=fp32:chw,fp32:chw,fp16:chw,bool:chw \
        --minShapes=image:1x1x240x272,keypoint_threshold:1x1 \
        --optShapes=image:1x1x320x424,keypoint_threshold:1x1 \
        --maxShapes=image:1x1x320x424,keypoint_threshold:1x1 \
        --fp16
endif

# Retinify: one plan, one profile; min/max shapes cover RealSense (480x848) and Looper (640x544).
# Keep pre-softmax cost-volume aggregation (13 Convs) and final disparity output convolutions in FP16:
# INT8 noise in pre-softmax cost logits skews soft-argmin expectation (-0.97 px bias / +14.7% near-field VO scale drift);
# pinning the full cost-volume module eliminates both bias and mid-block INT8<->FP16 reformat overhead.
RETINIFY_COSTVOL_FP16 := RETINIFY/model/process_cost_volume/block3d/conv1/Conv:fp16,RETINIFY/model/process_cost_volume/block3d/conv2/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_1/conv1/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_1/conv2/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_2/conv_shortcut/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_2/conv1/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_2/conv2/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_3/conv_shortcut/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_3/conv1/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_3/conv2/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_4/conv1/Conv:fp16,RETINIFY/model/process_cost_volume/block2d_4/conv2/Conv:fp16,RETINIFY/model/process_cost_volume/conv_out/Conv:fp16
RETINIFY_OUT_FP16 := $(RETINIFY_COSTVOL_FP16),RETINIFY/model/disparity_refinement/conv_out/Conv:fp16,RETINIFYfilter_/Conv:fp16,RETINIFYfilter_/Conv_1:fp16,RETINIFYfilter_/Conv_2:fp16
ifeq ($(RETINIFY_PRECISION),int8)
$(RETINIFY_ENGINE): $(RETINIFY_ONNX) $(RETINIFY_CALIB) Makefile
	$(TRTEXEC) --onnx=$< --saveEngine=$@ --calib=$(RETINIFY_CALIB) \
        --minShapes=left:1x480x544x1,right:1x480x544x1 \
        --optShapes=left:1x640x544x1,right:1x640x544x1 \
        --maxShapes=left:1x640x848x1,right:1x640x848x1 \
        --precisionConstraints=prefer \
        --layerPrecisions='$(RETINIFY_OUT_FP16)' \
        --memPoolSize=workspace:1024 --skipInference \
        --fp16 --int8
else
$(RETINIFY_ENGINE): $(RETINIFY_ONNX) Makefile
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        --minShapes=left:1x480x544x1,right:1x480x544x1 \
        --optShapes=left:1x640x544x1,right:1x640x544x1 \
        --maxShapes=left:1x640x848x1,right:1x640x848x1 \
        --precisionConstraints=obey \
        --layerPrecisions='/cost_volume/Unsqueeze:fp16,/cost_volume/post_process/conv_block3/conv_block3.0/BatchNormalization:fp32,/cost_volume/post_process/norm/norm.0/BatchNormalization:fp32,/disparity_refinement/disp_block3/disp_block3.2/block/block.0/BatchNormalization:fp32,/disparity_refinement/disp_block3/disp_block3.2/block/block.1/Relu:fp32,/disparity_refinement/disp_block5/disp_block5.9/bn/block/block.0/BatchNormalization:fp32,/disparity_refinement/disp_block5/disp_block5.9/bn/block/block.1/Relu:fp32,/disparity_refinement/disp_block5/disp_block5.10/block/block.0/BatchNormalization:fp32,/disparity_refinement/disp_block5/disp_block5.10/block/block.1/Relu:fp32,/disparity_refinement/upsample2_conv/upsample2_conv.0/BatchNormalization:fp32' \
        --fp16
endif

# foundation_stereo.onnx export settings:
#   --valid_iters 4
#   --max_disp 192
$(FOUNDATION_STEREO_ENGINE): $(FOUNDATION_STEREO_ONNX)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ --builderOptimizationLevel=1

$(SIGLIP_IMAGE_ENGINE): $(SIGLIP_IMAGE_ONNX)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        $(if $(SIGLIP_IMAGE_SHAPES),--shapes=$(SIGLIP_IMAGE_SHAPES),) --fp16

$(SIGLIP_TEXT_ENGINE): $(SIGLIP_TEXT_ONNX)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ \
        $(if $(SIGLIP_TEXT_SHAPES),--shapes=$(SIGLIP_TEXT_SHAPES),) --fp16


benchmark-int8: $(SUPERPOINT_ENGINE) $(LIGHTGLUE_ENGINE) $(RETINIFY_ENGINE) ## Compare INT8 vs FP16 latency and stereo VO accuracy
	$(PYTHON) ../../tests/test_int8_quantization.py --benchmark

clean: ## Remove generated TensorRT plans and calibration caches for this architecture
	rm -f *_$(ARCH).plan *_$(ARCH).calib $(LIGHTGLUE_QDQ_ONNX)
