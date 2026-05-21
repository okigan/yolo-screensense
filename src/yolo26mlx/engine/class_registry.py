# Copyright (c) 2026 webAI, Inc.
"""
Class Registry — Global ID mapping across multiple YOLO model class spaces.

Different YOLO models may use different class ID spaces (COCO 0–79, custom 0–N).
This module provides a global registry that:

- Registers each model's class list with a model index
- Allocates global IDs (0..N-1) across all models
- Remaps local class IDs to global IDs
- Merges class name lists without conflicts
"""

from typing import Any


def _is_generic_name(name: str) -> bool:
    """Check if a name is a placeholder (classN, clsN) rather than a real class name."""
    s = str(name).strip().lower()
    return s.startswith("class") or s.startswith("cls")


class ClassRegistry:
    """Global class ID registry for multi-model fusion.

    Attributes:
        id_map: Dict mapping (model_idx, local_id) → global_id
        global_names: Dict mapping global_id → human-readable name
        model_names: Dict mapping model_idx → list of names
        next_global_id: Counter for next available global ID
    """

    def __init__(self):
        """Initialize an empty registry."""
        self.id_map: dict[tuple[int, int], int] = {}
        self.global_names: dict[int, str] = {}
        self.model_names: dict[int, list[str]] = {}
        self.next_global_id: int = 0

    def add_model(self, model_idx: int, names: dict[int, str] | list[str]) -> int:
        """Register a model's class space.

        Allocates global IDs for all classes in the model's name list.
        If a class name already exists (non-generic), the existing global ID
        is reused. Otherwise, a new global ID is allocated.

        Args:
            model_idx: Integer index identifying this model.
            names: Class names — either a dict {local_id: name} or a list [name0, name1, ...].

        Returns:
            Number of classes registered for this model.

        Example:
            >>> reg = ClassRegistry()
            >>> reg.add_model(0, {0: "person", 1: "car", 2: "bike"})
            >>> reg.add_model(1, {0: "helmet", 1: "vest", 2: "person"})
            # Model 1's "person" reuses global ID 0; helmet gets 3, vest gets 4
        """
        if isinstance(names, dict):
            items = sorted(names.items())  # Sort by local_id for determinism
        elif isinstance(names, list | tuple):
            items = list(enumerate(names))
        else:
            raise ValueError(f"names must be dict or list, got {type(names)}")

        registered = 0
        for local_id, name in items:
            global_id = self._resolve_name(local_id, name)
            self.id_map[(model_idx, int(local_id))] = int(global_id)
            registered += 1

        self.model_names[model_idx] = [name for _, name in items]
        return registered

    def _resolve_name(self, local_id: int, name: str) -> int:
        """Resolve a class name to a global ID.

        - If the name is already registered (and non-generic), reuse its global ID.
        - Otherwise, allocate a new global ID.

        Args:
            local_id: Local class ID in the model's space.
            name: Class name.

        Returns:
            Global class ID.
        """
        # Check if this exact name already has a global ID
        for gid, gname in self.global_names.items():
            if gname == name and not _is_generic_name(name):
                return gid

        # Allocate new global ID
        gid = self.next_global_id
        self.next_global_id += 1

        # Only store non-generic names; generic names fall back to "classN"
        if not _is_generic_name(name):
            self.global_names[gid] = name
        else:
            self.global_names[gid] = f"class{local_id}"

        return gid

    def remap_boxes(self, boxes_data: list | Any, model_idx: int) -> list[tuple]:
        """Remap a list of box tuples from local to global class IDs.

        Each box is expected as a tuple/list: [x1, y1, x2, y2, conf, local_cls].

        Args:
            boxes_data: List of box tuples/arrays with shape (N, 6).
            model_idx: Model index to look up remappings for.

        Returns:
            List of box tuples with global class IDs in column 5.
        """
        remapped = []
        for box in boxes_data:
            local_cls = int(box[5])
            global_cls = self.id_map.get((model_idx, local_cls), local_cls)
            remapped.append(list(box[:5]) + [global_cls])
        return remapped

    def get_global_name(self, global_id: int) -> str:
        """Get the human-readable name for a global class ID.

        Args:
            global_id: Global class ID.

        Returns:
            Class name string.
        """
        return self.global_names.get(global_id, f"class{global_id}")

    def get_model_name(self, model_idx: int, local_id: int) -> str:
        """Get the name for a local class ID in a specific model.

        Args:
            model_idx: Model index.
            local_id: Local class ID.

        Returns:
            Class name string.
        """
        names = self.model_names.get(model_idx, [])
        if 0 <= local_id < len(names):
            return names[local_id]
        return f"class{local_id}"

    @property
    def names(self) -> dict[int, str]:
        """Unified class names dict {global_id: name}."""
        return dict(self.global_names)

    def __repr__(self) -> str:
        return (
            f"ClassRegistry(models={len(self.model_names)}, "
            f"classes={len(self.global_names)}, "
            f"global_ids=0..{self.next_global_id - 1})"
        )
