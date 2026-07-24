import argparse
import re

import torch
import sys
sys.path.append('./')
from instructsam.models import load_pretrained_model
from instructsam import mm_infer_segmentation
from PIL import Image
import torch.nn.functional as F
import numpy as np
from pathlib import Path

# <|object_ref_start|>NAME<|object_ref_end|> spans in the model's text
# output name each detected object; used so per-object output files carry
# semantic names rather than positional indexes.
_OBJECT_REF_RE = re.compile(r"<\|object_ref_start\|>(.*?)<\|object_ref_end\|>")


def _safe_name(s: str, max_len: int = 60) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s)[:max_len]


def infer_and_vis(query, image_path, processor, model, tokenizer, output_dir):
    contents = []
    contents.append({"type": "image", "image": image_path})
    contents.append({"type": "text", "text": query})

    conversation = [{"role": "user", "content": contents}]

    output, masks, cls_score = mm_infer_segmentation(
        image_path,
        processor,
        conversation,
        model,
        tokenizer
    )
    print(output)

    # mm_infer_segmentation returns (text, None, None) when the seg-head
    # forward raises internally (e.g. accelerate offloading placing
    # modules on meta, or an incompatible transformers version). Was
    # previously swallowed by `if masks is not None:` — user got the
    # printed text output and no masks with no explanation.
    if masks is None or cls_score is None:
        print(
            "\n[infer.py] segmentation head returned no masks — look for "
            "a 'Segmentation inference error:' line above. Common causes: "
            "accelerate device offloading (try device_map={'': 'cuda:0'} "
            "or {'': 'cpu'}); incompatible transformers version.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Shape guard — output is set-prediction, one row per object with
    # N_SLOTS candidate masks per object.
    if masks.ndim != 4 or cls_score.ndim != 2:
        print(
            f"\n[infer.py] unexpected output shape "
            f"(masks={tuple(masks.shape)}, cls={tuple(cls_score.shape)}); "
            f"expected masks=(N_OBJECTS, N_SLOTS, H, W), "
            f"cls=(N_OBJECTS, N_SLOTS).",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_image = Image.open(image_path).convert("RGBA")
    width, height = original_image.size

    alpha_value = 128  # 0~255，数值越大越不透明

    # Parse per-object names once so the enumeration below can label
    # each output file semantically (`box.png` etc.).
    object_names = _OBJECT_REF_RE.findall(str(output))
    n_objects = masks.shape[0]
    safe_query = _safe_name(query, max_len=80)

    # Previously this loop iterated `masks.shape[1]` (== N_SLOTS = 10)
    # and always indexed `masks[:, i:i+1]` followed by `pred_masks[0, 0]`
    # — so multi-object queries only ever saved 10 slot candidates for
    # object[0]; objects 1..N-1 were dropped from disk. Iterate objects
    # instead and pick each object's winning slot via
    # argmax(cls_score[k]) — the standard set-prediction consumption
    # pattern (see DCDmllm/InstructSAM#3).
    for k in range(n_objects):
        best_slot = int(cls_score[k].argmax())
        obj_name = object_names[k] if k < len(object_names) else f"object_{k}"
        mask = masks[k:k+1, best_slot:best_slot+1]

        pred_masks = F.interpolate(
            mask.float(),
            size=(height, width),
            mode='bilinear',
            align_corners=False
        )

        # 二值化
        pred_masks = (pred_masks > 0)

        # 转成 0/255 的 uint8
        pred_mask_np = pred_masks[0, 0].detach().cpu().numpy().astype(np.uint8) * 255

        # 转成 PIL 灰度图，再转 RGBA
        pil_mask = Image.fromarray(pred_mask_np, mode="L")

        color_overlay = Image.new("RGBA", (width, height), (255, 0, 0, 0))  # 红色，可改成其他颜色
        # 把灰度 mask 缩放透明度到 alpha_value
        alpha_mask = pil_mask.point(lambda p: int(p > 0) * alpha_value)

        # 把带透明度的颜色层叠加到原图上
        overlay = Image.new("RGBA", (width, height), (255, 0, 0, 0))
        overlay.putalpha(alpha_mask)

        combined = Image.alpha_composite(original_image, overlay)
        combined.save(output_dir / f'{safe_query}_obj{k}_{_safe_name(obj_name)}.png')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default='work_dirs/stage2')
    parser.add_argument("--query", type=str, default="Please segment 'the man on the left' in the image.") #person, tree, car, road, tv, cup, table and phone
    parser.add_argument("--image-path", type=str, default='assets/desert.jpg')
    parser.add_argument("--output-dir", type=str, default='vis')
    args = parser.parse_args()

    tokenizer, model, processor = load_pretrained_model(args.model_path, None, attn_implementation='sdpa')

    model.to(torch.bfloat16)
    query = args.query
    image_path = args.image_path

    infer_and_vis(query, image_path, processor, model, tokenizer, args.output_dir)




if __name__ == "__main__":
    main()
