# Modified for SYD-MOTR - Track storage
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).
# Modified from MeMOTR (https://github.com/MCG-NJU/MeMOTR)

import torch
from collections import OrderedDict
from typing import Optional, Union, Dict, List, MutableMapping, Any, TypeVar
from ..common import logits_to_scores

# Preserve subclass type through factory-like methods for static typing.
T_Instances = TypeVar("T_Instances", bound="BaseInstances")


class BaseInstances(object):
    """
    Track the base class of the instance.

    This class provides the basic structure required for tracking instances to manage the target data in each frame of
    the image.Data management allows instances to be sliced and indexed like Tensors, and when there is no target,
    it enables data output of length 0 to ensure the shape of Tensor-type data
    """

    DEFAULT_MEMORY_LEN = 16
    DEFAULT_LONGTERM_MEMORY_LEN = 4

    _FIELD_REGISTRY: OrderedDict[str, Any] = OrderedDict(
        [
            # Persistent track state.
            ("ids", {"size": lambda self: (self._len,), "dtype": torch.long, "fill": -1}),
            ("states", {"size": lambda self: (self._len,), "dtype": torch.long, "fill": 4}),
            ("boxes", {"size": lambda self: (self._len, 4), "dtype": torch.float32, "fill": 0.5}),
            ("logits", {"size": lambda self: (self._len, self.num_classes), "dtype": torch.float32, "fill": 0.0}),
            ("labels", {"size": lambda self: (self._len,), "dtype": torch.long, "fill": -1}),
            ("miss_count", {"size": lambda self: (self._len,), "dtype": torch.long, "fill": -1}),
            # Raw look-again history.
            (
                "memory_tokens",
                {
                    "size": lambda self: (self._len, self.memory_len, self.hidden_dim),
                    "dtype": torch.float32,
                    "fill": 0.0,
                },
            ),
            (
                "memory_boxes",
                {"size": lambda self: (self._len, self.memory_len, 4), "dtype": torch.float32, "fill": 0.0},
            ),
            (
                "memory_scores",
                {"size": lambda self: (self._len, self.memory_len), "dtype": torch.float32, "fill": 0.0},
            ),
            (
                "memory_frame_idx",
                {"size": lambda self: (self._len, self.memory_len), "dtype": torch.long, "fill": -1},
            ),
            (
                "memory_record_ids",
                {"size": lambda self: (self._len, self.memory_len), "dtype": torch.long, "fill": -1},
            ),
            ("memory_write_ptr", {"size": lambda self: (self._len,), "dtype": torch.long, "fill": 0}),
            ("memory_valid_cnt", {"size": lambda self: (self._len,), "dtype": torch.long, "fill": 0}),
            (
                "longterm_memory_tokens",
                {
                    "size": lambda self: (self._len, self.longterm_memory_len, self.hidden_dim),
                    "dtype": torch.float32,
                    "fill": 0.0,
                    "lazy": True,
                },
            ),
            (
                "longterm_memory_record_ids",
                {
                    "size": lambda self: (self._len, self.longterm_memory_len),
                    "dtype": torch.long,
                    "fill": -1,
                    "lazy": True,
                },
            ),
            (
                "compress_pending",
                {"size": lambda self: (self._len,), "dtype": torch.bool, "fill": False, "lazy": True},
            ),
        ]
    )
    _tensor_attrs = tuple(_FIELD_REGISTRY.keys())
    _lazy_tensor_attrs = tuple(name for name, spec in _FIELD_REGISTRY.items() if spec.get("lazy", False))

    frame_height: float
    frame_width: float
    hidden_dim: int
    num_classes: int
    frame: int
    _len: int
    device: torch.device
    memory_len: int
    longterm_memory_len: int

    # Persistent track state.
    ids: torch.Tensor
    states: torch.Tensor
    boxes: torch.Tensor
    logits: torch.Tensor
    labels: torch.Tensor
    miss_count: torch.Tensor

    # Raw look-again history.
    memory_tokens: torch.Tensor
    memory_boxes: torch.Tensor
    memory_scores: torch.Tensor
    memory_frame_idx: torch.Tensor
    memory_record_ids: torch.Tensor
    memory_write_ptr: torch.Tensor
    memory_valid_cnt: torch.Tensor
    longterm_memory_tokens: torch.Tensor
    longterm_memory_record_ids: torch.Tensor
    compress_pending: torch.Tensor

    def __init__(
        self,
        frame_height: float,
        frame_width: float,
        hidden_dim: int,
        num_classes: int,
        frame: int,
        device: torch.device,
        memory_len: int = 16,
        longterm_memory_len: int = 4,
        **kwargs,
    ):
        if not isinstance(memory_len, int) or isinstance(memory_len, bool) or memory_len < 1:
            raise ValueError(f"memory_len must be a positive integer, got {memory_len!r}")
        if (
            not isinstance(longterm_memory_len, int)
            or isinstance(longterm_memory_len, bool)
            or longterm_memory_len < 1
        ):
            raise ValueError(
                f"longterm_memory_len must be a positive integer, got {longterm_memory_len!r}"
            )
        object.__setattr__(self, "frame_height", frame_height)
        object.__setattr__(self, "frame_width", frame_width)
        object.__setattr__(self, "hidden_dim", hidden_dim)
        object.__setattr__(self, "num_classes", num_classes)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "memory_len", memory_len)
        object.__setattr__(self, "longterm_memory_len", longterm_memory_len)
        object.__setattr__(self, "_len", 0)

        tensor_values: dict[str, torch.Tensor | None] = {}
        pending_defaults: list[str] = []
        length: int | None = None

        for name, spec in self._FIELD_REGISTRY.items():
            if name in kwargs:
                tensor = kwargs.pop(name)
                if tensor is not None:
                    tensor = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
                    tensor = tensor.to(device)
                    if name in {
                        "memory_boxes",
                        "memory_frame_idx",
                        "memory_record_ids",
                        "memory_tokens",
                        "memory_scores",
                    }:
                        if tensor.ndim < 2 or int(tensor.shape[1]) != memory_len:
                            raise ValueError(
                                f"Tensor '{name}' memory length mismatch: expected {memory_len}, "
                                f"got shape {tuple(tensor.shape)}"
                            )
                    if name in {"longterm_memory_tokens", "longterm_memory_record_ids"}:
                        if tensor.ndim < 2 or int(tensor.shape[1]) != longterm_memory_len:
                            raise ValueError(
                                f"Tensor '{name}' long-term memory length mismatch: "
                                f"expected {longterm_memory_len}, got shape {tuple(tensor.shape)}"
                            )
                    tensor_len = len(tensor)
                    if length is None:
                        length = tensor_len
                    elif tensor_len != length:
                        raise ValueError(f"Inconsistent tensor length in kwargs: expected {length}, got {tensor_len}")
                tensor_values[name] = tensor
            else:
                if spec.get("lazy", False):
                    tensor_values[name] = None
                else:
                    pending_defaults.append(name)

        if kwargs:
            raise AttributeError(
                f"{self.__class__.__name__} init does not support attributes: {', '.join(kwargs.keys())}"
            )

        object.__setattr__(self, "_len", length or 0)

        for name in pending_defaults:
            tensor_values[name] = self._get_alignment_properties(name)

        for name, tensor in tensor_values.items():
            object.__setattr__(self, name, tensor)

    def __len__(self) -> int:
        """Return the number of tracked instances."""
        return self._len

    def __getattribute__(self, name: str):
        tensor_attrs = object.__getattribute__(self, "_tensor_attrs")
        if name in tensor_attrs:
            attr_dict = object.__getattribute__(self, "__dict__")
            value = attr_dict.get(name, None)
            if value is None:
                lazy_attrs = object.__getattribute__(self, "_lazy_tensor_attrs")
                if name in lazy_attrs:
                    tensor = object.__getattribute__(self, "_get_alignment_properties")(name)
                    object.__setattr__(self, name, tensor)
                    return tensor
            return value
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value):
        tensor_attrs = object.__getattribute__(self, "_tensor_attrs")
        if name in tensor_attrs:
            if value is not None:
                device = object.__getattribute__(self, "device")
                if not isinstance(value, torch.Tensor):
                    value = torch.as_tensor(value, device=device)
                else:
                    value = value.to(device)
                expected_len = object.__getattribute__(self, "_len")
                if len(value) != expected_len:
                    raise ValueError(f"Tensor '{name}' length mismatch: expected {expected_len}, got {len(value)}")
            object.__setattr__(self, name, value)
        else:
            object.__setattr__(self, name, value)

    def __getitem__(self: T_Instances, item: Union[int, slice, torch.Tensor, List[int], List[bool]]) -> T_Instances:
        if isinstance(item, (list, tuple)):
            item = torch.tensor(item, device=self.device)

        if isinstance(item, int):
            if not (-len(self) <= item < len(self)):
                raise IndexError(f"Index {item} out of range for length {len(self)}")
            item = slice(item, item + 1)
        elif isinstance(item, torch.Tensor):
            if item.dim() != 1:
                raise ValueError(f"Index tensor must be 1D, got shape {item.shape}")
            if item.dtype == torch.bool:
                if item.numel() != len(self):
                    raise ValueError(f"Boolean index length mismatch: {item.numel()} vs {len(self)}")
            elif item.dtype not in (torch.int32, torch.int64, torch.long):
                raise TypeError(f"Unsupported tensor dtype: {item.dtype}")
        elif not isinstance(item, slice):
            raise TypeError(f"Unsupported index type: {type(item)}")

        attr_dict = object.__getattribute__(self, "__dict__")
        tensor_kwargs = {
            name: (attr_dict[name][item] if attr_dict[name] is not None else None)
            for name in self._tensor_attrs
        }

        return self.__class__(
            frame_height=self.frame_height,
            frame_width=self.frame_width,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            frame=self.frame,
            device=self.device,
            memory_len=self.memory_len,
            longterm_memory_len=self.longterm_memory_len,
            **tensor_kwargs,
        )

    def _get_alignment_properties(self, name) -> torch.Tensor:
        """
        Generate default tensor with proper shape and dtype for tensor attributes.

        This method creates default tensors for tensor attributes when they are None
        or need to be initialized. The tensors are created with the specified length
        and appropriate dimensions based on the attribute type.

        Args:
            name (str): Name of the tensor attribute
            _len (int, optional): Length for the tensor. If None, uses self._len

        Returns:
            torch.Tensor: Default tensor with proper shape and dtype

        Raises:
            AttributeError: If the attribute name is not recognized

        Note:
            - boxes: (len, 4) with center at (0.5, 0.5)
            - logits: (len, num_classes)
            - memory_boxes: (len, memory_len, 4)
            - memory_frame_idx: (len, memory_len) with -1 padding
            - memory_record_ids: (len, memory_len) with -1 padding
            - memory_tokens: (len, memory_len, hidden_dim)
            - memory_scores: (len, memory_len)
            - memory_write_ptr, memory_valid_cnt: (len,)
            - longterm_memory_tokens: (len, longterm_memory_len, hidden_dim)
            - longterm_memory_record_ids: (len, longterm_memory_len) with -1 padding
            - compress_pending: (len,) bool
            - ids, labels, miss_count: (len,) with -1 padding
        """
        if name in self._tensor_attrs:
            f = self._FIELD_REGISTRY[name]
            res = torch.full(size=f["size"](self), fill_value=f["fill"], dtype=f["dtype"], device=self.device)
            if name == "boxes":
                res[:, 2:] = 0.0
            return res
        else:
            raise AttributeError(f"get_alignment_properties get an unknown attribute name:{name}")

    # ================== External API ================== #
    @property
    def area(self) -> torch.Tensor:
        if self._len == 0:
            return torch.zeros((0,), dtype=torch.float32, device=self.device)
        return self.boxes[:, 2] * self.boxes[:, 3]

    @property
    def scores(self) -> torch.Tensor:
        if self._len == 0:
            return torch.zeros((0,), dtype=torch.float32, device=self.device)
        return torch.max(logits_to_scores(self.logits), dim=1).values

    def clone(self: T_Instances) -> T_Instances:
        attr_dict = object.__getattribute__(self, "__dict__")
        tensor_kwargs = {
            name: (attr_dict[name].clone() if attr_dict[name] is not None else None) for name in self._tensor_attrs
        }
        return self.__class__(
            frame_height=self.frame_height,
            frame_width=self.frame_width,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            frame=self.frame,
            device=self.device,
            memory_len=self.memory_len,
            longterm_memory_len=self.longterm_memory_len,
            **tensor_kwargs,
        )

    @classmethod
    def init_from_infos(
        cls: type[T_Instances],
        infos: List[Dict[str, Any]],
        hidden_dim: int,
        num_classes: int,
        device: torch.device = torch.device("cpu"),
        memory_len: int = 16,
        longterm_memory_len: int = 4,
        kwargs: Optional[List[Dict]] = None,
    ) -> List[T_Instances]:
        """Build one independent instance container for every frame-info entry."""
        if kwargs is None:
            kwargs = [{} for _ in infos]
        elif len(kwargs) != len(infos):
            raise ValueError(f"kwargs length {len(kwargs)} does not match infos length {len(infos)}")

        instances: List[T_Instances] = []
        for info, inst_kwargs in zip(infos, kwargs):
            if "org_shape" not in info:
                raise KeyError("Every info entry must contain org_shape to initialize instances.")
            instances.append(
                cls(
                    frame_height=info["org_shape"][1],
                    frame_width=info["org_shape"][0],
                    hidden_dim=hidden_dim,
                    num_classes=num_classes,
                    frame=0,
                    device=device,
                    memory_len=memory_len,
                    longterm_memory_len=longterm_memory_len,
                    **(inst_kwargs or {}),
                )
            )
        return instances

    @classmethod
    def init_tracks(
        cls: type[T_Instances],
        batch: MutableMapping[str, Any],
        hidden_dim: int,
        num_classes: int,
        device: torch.device = torch.device("cpu"),
        memory_len: int = 16,
        longterm_memory_len: int = 4,
        kwargs: Optional[List[Dict]] = None,
    ) -> List[T_Instances]:
        if "infos" not in batch:
            raise KeyError("batch must contain 'infos' to initialize track instances")

        infos = batch["infos"]
        if len(infos) == 0:
            return []

        return cls.init_from_infos(
            infos=list(infos[0]),
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            device=device,
            memory_len=memory_len,
            longterm_memory_len=longterm_memory_len,
            kwargs=kwargs,
        )

    @classmethod
    def cat(cls: type[T_Instances], instance1: T_Instances, instance2: T_Instances) -> T_Instances:
        if instance1 is None or instance2 is None or type(instance1) is not type(instance2):
            raise TypeError("Both instances must be non-null and of the same type for concatenation")
        if len(instance1) == 0:
            return instance2.clone()
        if len(instance2) == 0:
            return instance1.clone()
        if instance1.memory_len != instance2.memory_len:
            raise ValueError(
                f"Cannot concatenate instances with different memory lengths: "
                f"{instance1.memory_len} vs {instance2.memory_len}"
            )
        if instance1.longterm_memory_len != instance2.longterm_memory_len:
            raise ValueError(
                "Cannot concatenate instances with different long-term memory lengths: "
                f"{instance1.longterm_memory_len} vs {instance2.longterm_memory_len}"
            )

        tensor_kwargs: Dict[str, Optional[torch.Tensor]] = {}
        attr_dict_1 = object.__getattribute__(instance1, "__dict__")
        attr_dict_2 = object.__getattribute__(instance2, "__dict__")
        for name in cls._tensor_attrs:
            t1 = attr_dict_1[name]
            t2 = attr_dict_2[name]
            spec = cls._FIELD_REGISTRY[name]
            if spec.get("lazy", False):
                if t1 is None and t2 is None:
                    tensor_kwargs[name] = None
                    continue
                lhs = t1 if t1 is not None else instance1._get_alignment_properties(name)
                rhs = t2 if t2 is not None else instance2._get_alignment_properties(name)
                tensor_kwargs[name] = torch.cat((lhs, rhs), dim=0)
            else:
                tensor_kwargs[name] = torch.cat((t1, t2), dim=0)

        return cls(
            frame_height=instance1.frame_height,
            frame_width=instance1.frame_width,
            hidden_dim=instance1.hidden_dim,
            num_classes=instance1.num_classes,
            frame=instance1.frame,
            device=instance1.device,
            memory_len=instance1.memory_len,
            longterm_memory_len=instance1.longterm_memory_len,
            **tensor_kwargs,
        )

    @classmethod
    def as_like(
        cls: type[T_Instances],
        instance: "BaseInstances",
        memory_len: int | None = None,
        longterm_memory_len: int | None = None,
        **kwargs: Any,
    ) -> T_Instances:
        return cls(
            frame_height=instance.frame_height,
            frame_width=instance.frame_width,
            hidden_dim=instance.hidden_dim,
            num_classes=instance.num_classes,
            frame=instance.frame,
            device=instance.device,
            memory_len=instance.memory_len if memory_len is None else memory_len,
            longterm_memory_len=(
                instance.longterm_memory_len if longterm_memory_len is None else longterm_memory_len
            ),
            **kwargs,
        )
