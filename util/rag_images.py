from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image


@dataclass(frozen=True)
class PreparedImage:
    content: bytes = field(repr=False)
    content_type: str


def prepare_image_for_model(content: bytes, max_side: int) -> PreparedImage:
    if max_side <= 0:
        raise ValueError("max_side must be positive.")

    with Image.open(BytesIO(content)) as source:
        source.load()
        transparent = _has_transparency(source)
        target_mode = "RGBA" if transparent else "RGB"
        image = source if source.mode == target_mode else source.convert(target_mode)

        longest_side = max(image.size)
        if longest_side > max_side:
            scale = max_side / longest_side
            resized_size = (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            )
            image = image.resize(resized_size, resample=Image.Resampling.LANCZOS)

        output = BytesIO()
        if transparent:
            image.save(output, format="PNG")
            return PreparedImage(output.getvalue(), "image/png")
        image.save(output, format="JPEG", quality=90)
        return PreparedImage(output.getvalue(), "image/jpeg")


def _has_transparency(image: Image.Image) -> bool:
    return image.mode in {"LA", "PA", "RGBA"} or "transparency" in image.info
