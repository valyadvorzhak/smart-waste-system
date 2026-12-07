"""Class -> fraction harmonization (method of section 2.2 of the thesis).

The detector may be trained on different taxonomies (TACO-8, TrashNet-6, own photos);
downstream services only ever see the six fractions of separate collection.
"""
FRACTIONS = ["plastic", "film", "paper", "glass", "metal", "other"]

PHI = {
    # TACO (Roboflow taco-trash-data, 8 classes)
    "plastic": "plastic", "vinyl": "film", "paper": "paper", "glass": "glass",
    "can": "metal", "cigarette": "other", "food": "other", "trash-heap": "other",
    # TrashNet
    "cardboard": "paper", "metal": "metal", "trash": "other",
    # already harmonized models (6 fractions)
    "film": "film", "other": "other",
}


def to_fraction(label: str) -> str:
    return PHI.get(label.lower(), "other")

# Container streams of separate collection on a site: metal cans and film are collected together with
# plastic (yellow container), so they are not contamination of the plastic container.
CONTAINER_OF = {"plastic": "plastic", "film": "plastic", "metal": "plastic",
                "paper": "paper", "glass": "glass", "other": "other"}


def container_of(fraction: str) -> str:
    return CONTAINER_OF.get(fraction, "other")
