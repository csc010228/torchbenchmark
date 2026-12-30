FROM csc/pytorch:2.11.0-cu130-ubuntu22.04 AS deps

WORKDIR /workspace/torchbenchmark
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 \
        torchvision==0.26.0 torchaudio==2.11.0
ARG PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install pillow nvtx triton==3.6.0

FROM deps AS packages
COPY install.py requirements.txt ./
COPY utils/ utils/
COPY userbenchmark/__init__.py userbenchmark/
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 install.py --check-only && \
    python3 -m pip install -c build/constraints.txt -r requirements.txt

FROM deps AS vision
COPY torchbenchmark/models/ torchbenchmark/models/
RUN --mount=type=cache,id=torchbench-vision,target=/weights python3 - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from torch.hub import download_url_to_file
from torchvision import models

def cache_weight(weight):
    path = Path("/weights") / Path(weight.url).name
    if not path.exists():
        print(f"Downloading {path.name}", flush=True)
        download_url_to_file(weight.url, str(path), hash_prefix=path.stem.split("-")[-1], progress=False)
    copyfile(path, Path("/checkpoints") / path.name)

Path("/checkpoints").mkdir()
weights = [models.get_model_weights(name).IMAGENET1K_V1 for name in models.list_models(module=models)
           if Path("torchbenchmark/models", name).is_dir()]
weights.append(models.detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(cache_weight, weights))
PY

FROM packages AS sam_deps
COPY torchbenchmark/models/sam_fast/requirements.txt torchbenchmark/models/sam_fast/
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install -c build/constraints.txt -r torchbenchmark/models/sam_fast/requirements.txt

FROM sam_deps
COPY torchbenchmark/ torchbenchmark/
# SAM and SAM Fast share the same checkpoint and input data.
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 install.py sam && test -s torchbenchmark/models/sam/.data/sam_vit_h_4b8939.pth && \
    ln -s ../sam/.data torchbenchmark/models/sam_fast/.data

# Keep datasets and other model installers compatible with transformers 4.57.3.
ARG PIP_CONSTRAINT=/workspace/torchbenchmark/build/huggingface.txt
RUN echo 'huggingface-hub>=0.34,<1' > "$PIP_CONSTRAINT"
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 install.py $(cd torchbenchmark/models && echo hf_*) && python3 -m pip check

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 install.py $(cd torchbenchmark/models && echo detectron2_*)
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 install.py --skip sam sam_fast $(cd torchbenchmark/models && echo hf_* detectron2_*)

COPY userbenchmark/dynamo/dynamobench/*_models_list.txt userbenchmark/dynamo/dynamobench/
ARG HF_PUBLIC_ENDPOINT=https://hf-mirror.com
RUN --mount=type=cache,id=torchbench-public,target=/hub \
    HF_ENDPOINT="$HF_PUBLIC_ENDPOINT" HF_HUB_DISABLE_XET=1 HF_HUB_CACHE=/hub HF_HUB_DOWNLOAD_TIMEOUT=60 python3 - <<'PY'
from shutil import copytree
from effdet import create_model
from torchbenchmark import load_model_by_name

for name in ("timm_efficientnet", "timm_nfnet", "timm_regnet", "timm_resnest",
             "timm_vision_transformer", "doctr_det_predictor", "torch_multimodal_clip", "hf_clip"):
    print(f"Caching {name}", flush=True)
    load_model_by_name(name)(test="eval", device="cpu", batch_size=1)
create_model("tf_efficientdet_d1", pretrained_backbone=True)
copytree("/hub", "/root/.cache/huggingface/hub", dirs_exist_ok=True, symlinks=True)
PY

RUN --mount=type=secret,id=HF_TOKEN,env=HF_TOKEN python3 - <<'PY'
import os
if os.getenv("HF_TOKEN"):
    from diffusers import StableDiffusionPipeline
    StableDiffusionPipeline.download("stabilityai/stable-diffusion-2")
PY

ENV HF_HUB_OFFLINE=1
COPY --from=vision /checkpoints/ /root/.cache/torch/hub/checkpoints/
COPY . .
CMD ["bash"]
