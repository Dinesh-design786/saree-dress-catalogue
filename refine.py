import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

SHOTS = {
    "01-saree-front": (
        (290, 62, 830, 780),
        "front view of an adult Indian woman, brown skin, dark brown eyes, black hair in a low bun, "
        "small gold stud earrings, natural hands, blue blouse, elegant standing pose",
    ),
    "02-saree-side": (
        (306, 62, 786, 780),
        "three-quarter side profile of an adult Indian woman looking left, brown skin, dark brown eyes, "
        "black hair in a low bun, small gold stud earrings, natural hands, blue blouse",
    ),
    "03-dress-mannequin": (
        (0, 0, 1080, 1440),
        "headless tan linen garment display form on a brass pedestal, pale teal embroidered kurta "
        "with wide trousers and matching dupatta, symmetrical full length studio display",
    ),
}
PHOTO = (
    "high-end fashion catalogue photograph, seamless warm ivory backdrop, realistic materials, "
    "soft large studio light, photographic detail, eye-level camera"
)
NEGATIVE = "painting, vector, anime, CGI, illustration, doll, render, oversmoothed, deformed, extra fingers"


def composite(base, patch, protected, box, subject=None):
    """Feather the crop boundary and restore the exact RGB values on the garment."""
    width, height = box[2] - box[0], box[3] - box[1]
    patch = patch.resize((width, height), Image.Resampling.LANCZOS)
    alpha = Image.new("L", (width, height), 255)
    if box != (0, 0, *base.size):
        alpha = Image.new("L", (width, height))
        alpha.paste(255, (28, 28, width - 28, height - 28))
        alpha = alpha.filter(ImageFilter.GaussianBlur(10))
    if subject is not None:
        alpha = ImageChops.multiply(alpha, subject.crop(box))
    keep = protected.crop(box)
    alpha = ImageChops.multiply(alpha, ImageChops.invert(keep))
    result = base.copy()
    result.paste(patch, box[:2], alpha)
    if ImageChops.multiply(
        ImageChops.difference(base, result),
        Image.merge("RGB", (protected, protected, protected)),
    ).getbbox():
        raise RuntimeError("A protected fabric pixel changed.")
    return result


def subject_alpha(base):
    # The rendered studio has R-G=8 and G-B=12. Keep its pixels wherever
    # the photographed texture or procedural silhouette does not replace it.
    red, green, blue = base.split()
    midpoint = Image.new("L", base.size, 128)
    rg = ImageChops.difference(ImageChops.subtract(red, green, offset=120), midpoint)
    gb = ImageChops.difference(ImageChops.subtract(green, blue, offset=116), midpoint)
    delta = ImageChops.add(rg, gb)
    return delta.point(lambda d: 255 if d > 5 else 0).filter(
        ImageFilter.MaxFilter(7)
    ).filter(ImageFilter.GaussianBlur(3))


def settle_edges(base, result, name):
    # Pull the face into the body gradually and keep the original hand
    # silhouette when the broad pass drifts at the edge of the crop.
    if "saree" in name:
        body_mix = 0.28 if "side" in name else 0.76
        rows = []
        for y in range(base.height):
            body = min(1.0, max(0.0, (y - 279) / 42))
            hands = min(1.0, max(0.0, (y - 656) / 58))
            rows.append(round(255 * (1 - body * (1 - body_mix)) * (1 - hands)))
        alpha = Image.new("L", (1, base.height))
        alpha.putdata(rows)
        return Image.composite(result, base, alpha.resize(base.size))
    return Image.blend(base, result, 0.53)


def load_generator(path, device):
    import torch
    from diffusers import EulerDiscreteScheduler, StableDiffusionImg2ImgPipeline

    if device == "cpu":
        torch.set_num_threads(4)
    model = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(path.resolve()),
        local_files_only=True,
        variant="fp16",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(device)
    model.scheduler = EulerDiscreteScheduler.from_config(
        model.scheduler.config, timestep_spacing="trailing"
    )

    def generate(guide, description, strength, steps):
        width = 256 if device == "cpu" else 512
        size = (width, round(width * guide.height / guide.width / 8) * 8)
        with torch.inference_mode():
            return model(
                prompt=f"{PHOTO}, {description}",
                negative_prompt=NEGATIVE,
                image=guide.resize(size, Image.Resampling.LANCZOS),
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=5.0,
                generator=torch.Generator(device=device).manual_seed(7581),
            ).images[0]

    return generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path(".refinement/base"))
    parser.add_argument("--masks", type=Path, default=Path(".refinement/masks"))
    parser.add_argument("--output", type=Path, default=Path("catalogue"))
    parser.add_argument("--steps", type=int, default=13)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--shot", choices=SHOTS)
    parser.add_argument("--drafts", type=Path, help="Reuse existing first-pass renders")
    args = parser.parse_args()

    generate = None
    args.output.mkdir(exist_ok=True, parents=True)
    for name, (box, subject) in SHOTS.items():
        if args.shot and args.shot != name:
            continue
        print(f"Refining {name}", flush=True)
        filename = f"{name}.png"
        with Image.open(args.base / filename) as file:
            base = file.convert("RGB")
        with Image.open(args.masks / filename) as file:
            mask = file.convert("L")
        if mask.size != base.size or mask.getbbox() is None:
            raise ValueError(f"Invalid garment mask for {name}")

        draft = args.drafts / filename if args.drafts else None
        if draft is not None and draft.is_file():
            with Image.open(draft) as file:
                patch = file.convert("RGB").crop(box)
        else:
            if generate is None:
                generate = load_generator(args.model, args.device)
            patch = generate(
                base.crop(box), subject, 0.50 if "saree" in name else 0.43, args.steps
            )
            patch = composite(base, patch, mask, box).crop(box)
        result = composite(base, patch, mask, box, subject_alpha(base))
        result = settle_edges(base, result, name)
        if ImageChops.difference(base, result).getbbox() is None:
            raise RuntimeError(f"No refinement was applied to {name}")
        protected_rgb = Image.merge("RGB", (mask, mask, mask))
        if ImageChops.multiply(ImageChops.difference(base, result), protected_rgb).getbbox():
            raise RuntimeError(f"Protected garment pixels changed in {name}")
        result.save(args.output / filename)


if __name__ == "__main__":
    main()

