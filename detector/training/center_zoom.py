from PIL import Image


def center_zoom_crop(img: Image.Image, zoom_factor: float) -> Image.Image:
    """Center-crop to 1/zoom_factor of the image size, then downstream transforms resize."""
    if zoom_factor <= 1.0:
        return img

    w, h = img.size
    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)
    left = (w - new_w) // 2
    top = (h - new_h) // 2
    return img.crop((left, top, left + new_w, top + new_h))


def prepend_center_zoom_transform(loader, zoom_factor: float) -> None:
    """Prepend a center-zoom crop to the dataset transform chain on a timm loader."""
    from torchvision import transforms

    data_loader = loader.loader if hasattr(loader, 'loader') else loader
    dataset = data_loader.dataset
    zoom_tf = transforms.Lambda(lambda img: center_zoom_crop(img, zoom_factor))

    if dataset.transform is None:
        dataset.transform = zoom_tf
    else:
        dataset.transform = transforms.Compose([zoom_tf, dataset.transform])
