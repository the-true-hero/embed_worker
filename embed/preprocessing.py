"""Versioned resize policies shared by API metadata and GPU preprocessing."""

from enum import Enum


class PreprocessingPolicy(str, Enum):
    SMALL_288 = "small_288"
    SQUARE_288 = "square_288"
    SQUARE_320 = "square_320"

    @property
    def identifier(self):
        resize = {
            self.SMALL_288: "short288",
            self.SQUARE_288: "square288",
            self.SQUARE_320: "square320",
        }[self]
        return f"exif-white-firstframe-{resize}-imagenet-v1"

    @property
    def resize_size(self):
        return {
            self.SMALL_288: 288,
            self.SQUARE_288: (288, 288),
            self.SQUARE_320: (320, 320),
        }[self]

    def build_transform(self):
        # The API can read policy metadata without loading Torch or CUDA.
        from torchvision import transforms

        return transforms.Compose(
            [
                transforms.Resize(self.resize_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
