# Copyright (c) 2026 webAI, Inc.
"""
COCO 80 Class Names

Standard COCO detection dataset class names, indexed by class ID 0-79.
Used for named class resolution in ensemble fusion.
"""

# COCO 80 object categories (in index order)
COCO80 = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def get_coco80_names() -> list[str]:
    """Return the COCO 80 class name list."""
    return list(COCO80)


def get_coco80_dict() -> dict[int, str]:
    """Return the COCO 80 class name dict {id: name}."""
    return {i: name for i, name in enumerate(COCO80)}


def get_ppe_names() -> list[str]:
    """Return the recommended PPE (Personal Protective Equipment) class names.
    
    8 classes covering common industrial/commercial safety equipment.
    """
    return [
        "helmet",
        "vest",
        "hardhat",
        "goggles",
        "gloves",
        "safety_shoe",
        "safety_helmet",
        "safety_vest",
    ]


def get_ppe_dict() -> dict[int, str]:
    """Return the PPE class name dict {id: name}."""
    return {i: name for i, name in enumerate(get_ppe_names())}
