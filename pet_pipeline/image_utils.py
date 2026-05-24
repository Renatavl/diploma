from PIL import Image


def letterbox_to_square(pil_img: Image.Image, size: int = 640) -> Image.Image:
    img = pil_img.convert("RGB")
    width, height = img.size
    scale = min(size / width, size / height)
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    resized = img.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def pad_box_xyxy(x1: float, y1: float, x2: float, y2: float, pad_ratio: float, width: int, height: int):
    box_width = x2 - x1
    box_height = y2 - y1
    pad_x = box_width * pad_ratio
    pad_y = box_height * pad_ratio
    nx1 = max(0, int(round(x1 - pad_x)))
    ny1 = max(0, int(round(y1 - pad_y)))
    nx2 = min(width - 1, int(round(x2 + pad_x)))
    ny2 = min(height - 1, int(round(y2 + pad_y)))
    return nx1, ny1, nx2, ny2
