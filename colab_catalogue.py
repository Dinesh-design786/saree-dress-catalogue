"""Run SDXL on a GPU and restore the original warped garment pixels."""
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps

MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
SHOTS = {
    "01-saree-front": "Full length front-facing fashion catalogue photograph of an adult South Indian woman, dark brown eyes, warm brown skin, black hair in a low bun, simple blue fitted blouse. Arms relaxed at her sides. The blue and cream saree panel hangs flat over one shoulder and touches the floor.",
    "02-saree-side": "Full length three-quarter side profile looking left, fashion catalogue photograph of an adult South Indian woman, warm brown skin, black hair in a low bun, simple blue fitted blouse. Arms relaxed at her sides. The blue and cream saree panel hangs from her shoulder, visible down to the floor.",
    "03-dress-mannequin": "Full length product catalogue photograph of a headless linen dressmaker mannequin on a slim brass stand. The mannequin displays a teal embroidered kurta, two wide trouser legs and a teal dupatta. Headless neck cap, complete hem, no person.",
}
LIGHT = "Professional studio photograph, matte warm ivory seamless background, subtle floor shadow, softbox at camera left, natural textures, 85 mm lens, even sharp focus, subject centered."


def restore_garment(generated, guide, protected):
    result = Image.composite(guide, generated, protected)
    changed = ImageChops.multiply(
        ImageChops.difference(result, guide), Image.merge("RGB", (protected,) * 3)
    )
    if changed.getbbox():
        raise RuntimeError("Garment pixels changed")
    return result


def render(root=Path("/content/catalogue-input"), output=Path("/content/catalogue-gpu")):
    import torch
    from diffusers import AutoPipelineForInpainting

    if not torch.cuda.is_available():
        raise RuntimeError("A Colab GPU runtime is required")
    print(torch.cuda.get_device_name(0))
    pipe = AutoPipelineForInpainting.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    )
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing()
    output.mkdir(parents=True, exist_ok=True)
    size = (768, 1024)

    for name, subject in SHOTS.items():
        filename = name + ".png"
        with Image.open(root / "base" / filename) as image:
            guide = image.convert("RGB")
        with Image.open(root / "masks" / filename) as image:
            protected = image.convert("L").point(lambda p: 255 if p else 0)
        if protected.size != guide.size or not protected.getbbox():
            raise ValueError(f"Invalid mask for {name}")
        # Expose a few pixels at the garment boundary for coherent lighting.
        # The hard mask restores those pixels after inference.
        edit = ImageOps.invert(protected.filter(ImageFilter.MinFilter(7)))
        generated = pipe(
            prompt=f"{subject} {LIGHT}",
            negative_prompt="illustration, CGI, cartoon, waxy face, extra limbs, extra hands, duplicate garment, pattern changes, floating fabric, decorative border, text, watermark",
            width=size[0], height=size[1],
            image=guide.resize(size, Image.Resampling.LANCZOS),
            mask_image=edit.resize(size, Image.Resampling.NEAREST),
            strength=0.91, guidance_scale=6.5, num_inference_steps=30,
            generator=torch.Generator(device="cuda").manual_seed(7230),
        ).images[0]
        finished = restore_garment(
            generated.resize(guide.size, Image.Resampling.LANCZOS), guide, protected
        )
        final = output / filename
        finished.save(final)
        print(final, protected.histogram()[255], "protected garment pixels verified")


def finalize(root, generated, output):
    """Remove the two observed edge artifacts, preserving the garment masks."""
    from PIL import ImageDraw

    output.mkdir(parents=True, exist_ok=True)
    for name in SHOTS:
        filename = name + ".png"
        with Image.open(generated / filename) as file:
            image = file.convert("RGB")
        with Image.open(root / "base" / filename) as file:
            base = file.convert("RGB")
        with Image.open(root / "masks" / filename) as file:
            keep = file.convert("L").point(lambda p: 255 if p else 0)
        if name == "01-saree-front":
            alpha = Image.new("L", image.size)
            ImageDraw.Draw(alpha).polygon(
                [(617, 309), (658, 308), (548, 476), (453, 648), (421, 666),
                 (433, 520), (448, 441), (551, 367)], fill=255
            )
            tone = ImageOps.grayscale(image).filter(ImageFilter.GaussianBlur(8))
            tone = tone.point(lambda value: round(21 + value * 0.12))
            blouse = Image.merge("RGB", (tone,) * 3)
            image = Image.composite(blouse, image, alpha.filter(ImageFilter.GaussianBlur(7)))
        elif name == "03-dress-mannequin":
            image = clean_dress_backdrop(image, keep)
        restore_garment(image, base, keep).save(output / filename)


def clean_dress_backdrop(image, keep):
    """Blend a continuous studio matte below the garment and retain the pedestal."""
    import numpy as np

    rgb = np.asarray(image, dtype=np.float32)
    y, x = np.ogrid[:image.height, :image.width]
    left = np.median(rgb[:, 44:76], axis=1)
    right = np.median(rgb[:, 1004:1036], axis=1)
    fraction = x[:, :, None] / (image.width - 1)
    matte = left[:, None, :] * (1 - fraction) + right[:, None, :] * fraction
    shadow = np.asarray(keep.filter(ImageFilter.GaussianBlur(38)), dtype=np.float32) / 255
    backdrop = Image.fromarray(
        np.clip(matte * (1 - 0.22 * shadow[:, :, None]), 0, 255).astype("uint8")
    )
    post = (y > 1090) & (y < 1260) & (abs(x - 543) < 30)
    foot = (y >= 1250) & (y < 1390) & (abs(x - 547) < 178)
    stand_pixels = (post | foot) & (rgb.mean(axis=2) < 171)
    stand = Image.fromarray(np.uint8(stand_pixels * 255)).filter(
        ImageFilter.MaxFilter(5)
    ).filter(ImageFilter.GaussianBlur(2))
    ramp = np.clip((y - 850) / 168, 0, 1) * 255
    alpha = Image.fromarray(np.uint8(np.broadcast_to(ramp, (image.height, image.width))))
    return Image.composite(backdrop, image, ImageChops.multiply(alpha, ImageOps.invert(stand)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/content/catalogue-input"))
    parser.add_argument("--intermediate", type=Path, default=Path("/content/catalogue-gpu"))
    parser.add_argument("--output", type=Path, default=Path("/content/catalogue-final"))
    args = parser.parse_args()
    render(args.input, args.intermediate)
    finalize(args.input, args.intermediate, args.output)
