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
PYTHON    ?= $(if $(wildcard ../../.venv/bin/python),../../.venv/bin/python,python3)
SIGLIP_IMAGE_SHAPES ?=
SIGLIP_TEXT_SHAPES ?=

# A plan is built aside ($@.tmp), synced and renamed into place: a power cut or a failed
# build never leaves a cut-off plan under its real name, which make would take as built and
# the nodes fail to load. One smaller than MIN_PLAN_BYTES -- the empty file a power cut left
# under an older Makefile -- counts as missing and is built again.
MIN_PLAN_BYTES ?= 65536
SAVE    = --saveEngine=$@.tmp
PUBLISH = sync $@.tmp && mv -f $@.tmp $@ && sync .
# trtexec that fails takes its cut-off $@.tmp with it (a plan can be hundreds of MB).
BUILD_PLAN = build() { $(TRTEXEC) "$$@" || { rm -f $@.tmp; exit 1; }; }; build
SMALL_PLANS := $(shell find . -maxdepth 1 -name '*_$(ARCH).plan' -size -$(MIN_PLAN_BYTES)c -printf '%f\n' 2>/dev/null)
$(foreach p,$(SMALL_PLANS),$(warning $(p) is under $(MIN_PLAN_BYTES) bytes: built again))

DINO_ONNX        := dinov2_base_224x224_fp16.onnx
SUPERPOINT_ONNX  := superpoint_fp16_dynamic.onnx
LIGHTGLUE_ONNX   := lightglue_fp16.onnx
RETINIFY_ONNX    := retinify_0_1_5_dynamic.onnx
FOUNDATION_STEREO_ONNX := foundation_stereo_11-33-40_256x320_4.onnx
SIGLIP_IMAGE_ONNX := siglip_vit_b_16_webli_image_fp16.onnx
SIGLIP_TEXT_ONNX  := siglip_vit_b_16_webli_text_fp16.onnx
# YOLOE-26n-seg with mover_classes' vocabulary baked in (yolo26-trt-deploy's export_onnx.py --classes
# person "robot dog" "wheeled robot" dog cyclist bicycle motorcycle car scooter wheelchair --agnostic);
# its names are in yoloe26n_seg_movers_dynamic.names.json.
YOLOE26N_SEG_ONNX := yoloe26n_seg_movers_dynamic.onnx


DINO_ENGINE       := $(basename $(DINO_ONNX))_$(ARCH).plan
LIGHTGLUE_ENGINE  := $(basename $(LIGHTGLUE_ONNX))_$(ARCH).plan

# One plan each per model:
# - SuperPoint: dynamic engine covering RealSense + Looper.
# - Retinify: one profile, min/max shapes for RealSense (480x848) and Looper (640x544).
SUPERPOINT_ENGINE := $(basename $(SUPERPOINT_ONNX))_$(ARCH).plan
RETINIFY_ENGINE   := $(basename $(RETINIFY_ONNX))_$(ARCH).plan
FOUNDATION_STEREO_ENGINE := $(basename $(FOUNDATION_STEREO_ONNX))_$(ARCH).plan
SIGLIP_IMAGE_ENGINE := $(basename $(SIGLIP_IMAGE_ONNX))_$(ARCH).plan
SIGLIP_TEXT_ENGINE  := $(basename $(SIGLIP_TEXT_ONNX))_$(ARCH).plan
YOLOE26N_SEG_ENGINE := $(basename $(YOLOE26N_SEG_ONNX))_$(ARCH).plan

# LightGlue takes and SuperPoint gives the descriptors in FP16 (map descriptors are stored
# FP16), and both plans follow this Makefile's flags. PLAN_IO_FP16=0 (environment or make
# argument) keeps FP32 I/O and no rebuild on a Makefile change: for a rig whose deployed plans
# predate FP16 I/O -- FP16 descriptors reach FP32 bindings through np.copyto's cast.
PLAN_IO_FP16 ?= 1
ifeq ($(PLAN_IO_FP16),1)
PLAN_IO_DEP   := Makefile
LIGHTGLUE_IO  := --inputIOFormats=fp32:chw,fp32:chw,fp16:chw,fp16:chw,bool:chw,bool:chw,int32:chw,int32:chw,fp32:chw
SUPERPOINT_IO := --outputIOFormats=fp32:chw,fp32:chw,fp16:chw,bool:chw
endif

FLEX_DESC := flexglue_descriptor_$(ARCH).plan
FLEX_MATCH := flexglue_matcher_prescale_cuda_$(ARCH).plan

# YOLOE-26n-seg is in `all`: object_detection_node runs it and the planner's occupancy layers
# read its masks, so a rig that builds its engines on first start needs it as much as the others.
ENGINES := $(DINO_ENGINE) $(LIGHTGLUE_ENGINE) $(SUPERPOINT_ENGINE) $(RETINIFY_ENGINE) $(SIGLIP_IMAGE_ENGINE) $(SIGLIP_TEXT_ENGINE) \
           $(YOLOE26N_SEG_ENGINE)

# A model the checkout holds only as its git-lfs pointer (never `git lfs pull`ed) cannot be built:
# `all` leaves its engine out with a warning instead of failing, so the other engines still build.
# Naming that engine (`make yoloe26n_seg`) still fails on it.
lfs_pointer = $(shell head -c 64 '$(1)' 2>/dev/null | grep -q git-lfs && echo y)
LFS_POINTER_ENGINES := $(foreach e,$(ENGINES),$(if $(call lfs_pointer,$(e:_$(ARCH).plan=.onnx)),$(e)))
$(foreach e,$(LFS_POINTER_ENGINES),$(warning $(e:_$(ARCH).plan=.onnx) is a git-lfs pointer (git lfs pull): $(e) is not built))
ENGINES := $(filter-out $(LFS_POINTER_ENGINES),$(ENGINES))

.PHONY: flexglue help all dinov2 superpoint lightglue retinify foundation_stereo siglip yoloe26n_seg clean FORCE
# A bare `make` is the help, also while $(SMALL_PLANS) below names a plan (its rule comes first).
.DEFAULT_GOAL := help

$(SMALL_PLANS): FORCE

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
yoloe26n_seg: $(YOLOE26N_SEG_ENGINE) ## Build YOLOE-26n-seg open-vocabulary segmentation engine

flexglue: $(FLEX_DESC) $(FLEX_MATCH) ## Build both FlexGlue engines

$(FLEX_DESC): flexglue_descriptor.onnx
	$(BUILD_PLAN) --onnx=$< $(SAVE) --fp16 --skipInference --memPoolSize=workspace:1024
	$(PUBLISH)

# CumSum is miscomputed by TensorRT 10.3 (Jetson); see patch_flexglue_matcher.py.
FLEX_MATCH_PATCHED_ONNX := flexglue_matcher_prescale_cuda_patched.onnx
.INTERMEDIATE: $(FLEX_MATCH_PATCHED_ONNX)
$(FLEX_MATCH_PATCHED_ONNX): flexglue_matcher_prescale_cuda.onnx patch_flexglue_matcher.py
	$(PYTHON) patch_flexglue_matcher.py $< $@.tmp || { rm -f $@.tmp; false; }
	mv -f $@.tmp $@

# FP16 attention (4096 tokens) overflows to NaN in the fused kernel and zeroes every match; run it in BF16.
$(FLEX_MATCH): $(FLEX_MATCH_PATCHED_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) --fp16 --bf16 --precisionConstraints=obey \
	    --layerPrecisions='node_of_standard_attention_*_scaled:bf16,node_of_standard_attention_*_prob:bf16,node_of_standard_attention_*_weighted:bf16' \
	    --skipInference --memPoolSize=workspace:3072 \
	    --minShapes=kpts0:1x1x2,kpts1:1x1x2 --optShapes=kpts0:1x512x2,kpts1:1x512x2 \
	    --maxShapes=kpts0:1x2048x2,kpts1:1x2048x2
	$(PUBLISH)

$(DINO_ENGINE): $(DINO_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        --shapes='pixel_values':1x3x224x224 --fp16
	$(PUBLISH)


$(LIGHTGLUE_ENGINE): $(LIGHTGLUE_ONNX) $(PLAN_IO_DEP)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        $(LIGHTGLUE_IO) \
        --precisionConstraints=obey \
        --layerPrecisions="/backbone/self_attn.0/inner_attn/Einsum:fp16","/backbone/self_attn.0/inner_attn_1/Einsum:fp16" \
        --fp16
	$(PUBLISH)

# SuperPoint: one plan, dynamic (RealSense 240x424 + Looper 320x272).
$(SUPERPOINT_ENGINE): $(SUPERPOINT_ONNX) $(PLAN_IO_DEP)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        $(SUPERPOINT_IO) \
        --minShapes=image:1x1x240x272 \
        --optShapes=image:1x1x320x424 \
        --maxShapes=image:1x1x320x424 \
        --fp16
	$(PUBLISH)

# Retinify: one plan, one profile; min/max shapes cover RealSense (480x848) and Looper (640x544).
$(RETINIFY_ENGINE): $(RETINIFY_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        --minShapes=left:1x480x544x1,right:1x480x544x1 \
        --optShapes=left:1x640x544x1,right:1x640x544x1 \
        --maxShapes=left:1x640x848x1,right:1x640x848x1 \
        --precisionConstraints=obey \
        --layerPrecisions='/cost_volume/Unsqueeze:fp16,/cost_volume/post_process/conv_block3/conv_block3.0/BatchNormalization:fp32,/cost_volume/post_process/norm/norm.0/BatchNormalization:fp32,/disparity_refinement/disp_block3/disp_block3.2/block/block.0/BatchNormalization:fp32,/disparity_refinement/disp_block3/disp_block3.2/block/block.1/Relu:fp32,/disparity_refinement/disp_block5/disp_block5.9/bn/block/block.0/BatchNormalization:fp32,/disparity_refinement/disp_block5/disp_block5.9/bn/block/block.1/Relu:fp32,/disparity_refinement/disp_block5/disp_block5.10/block/block.0/BatchNormalization:fp32,/disparity_refinement/disp_block5/disp_block5.10/block/block.1/Relu:fp32,/disparity_refinement/upsample2_conv/upsample2_conv.0/BatchNormalization:fp32' \
        --fp16
	$(PUBLISH)

# foundation_stereo.onnx export settings:
#   --valid_iters 4
#   --max_disp 192
$(FOUNDATION_STEREO_ENGINE): $(FOUNDATION_STEREO_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) --builderOptimizationLevel=1
	$(PUBLISH)

$(SIGLIP_IMAGE_ENGINE): $(SIGLIP_IMAGE_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        $(if $(SIGLIP_IMAGE_SHAPES),--shapes=$(SIGLIP_IMAGE_SHAPES),) --fp16
	$(PUBLISH)

$(SIGLIP_TEXT_ENGINE): $(SIGLIP_TEXT_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        $(if $(SIGLIP_TEXT_SHAPES),--shapes=$(SIGLIP_TEXT_SHAPES),) --fp16
	$(PUBLISH)

# YOLOE-26n-seg: grayscale uint8 [1,1,H,W] input, H/W padded to a multiple of 32 at runtime;
# one profile covers Looper (640x544) and RealSense (480x848 -> 480x864).
$(YOLOE26N_SEG_ENGINE): $(YOLOE26N_SEG_ONNX)
	$(BUILD_PLAN) --onnx=$< $(SAVE) \
        --minShapes=images:1x1x480x544 \
        --optShapes=images:1x1x640x544 \
        --maxShapes=images:1x1x640x864 \
        --fp16
	$(PUBLISH)


clean: ## Remove generated TensorRT plans for this architecture
	rm -f *_$(ARCH).plan *.tmp
