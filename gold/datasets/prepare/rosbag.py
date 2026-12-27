"""LiDAR scans from ROS 1 bags, read with the pure-Python ``rosbags`` library (no ROS installation needed).

Used by Newer College and NTU VIRAL. Bags compressed with lz4 or bz2 are read transparently.
"""
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.interfaces import Connection

FLOAT32 = 7  # sensor_msgs/PointField datatype


class BagTopic:
    """The messages of one topic in one or more bags (read in the order of their recording time)."""

    def __init__(self, bags: list[Path], topic: str):
        self.reader = AnyReader([Path(bag) for bag in bags])
        self.topic = topic

    def __enter__(self) -> "BagTopic":
        self.reader.open()
        self.connections = [c for c in self.reader.connections if c.topic == self.topic]
        if not self.connections:
            topics = sorted({c.topic for c in self.reader.connections})
            raise KeyError(f"topic {self.topic} not in the bags (topics: {topics})")
        return self

    def __exit__(self, *exc_info) -> None:
        self.reader.close()

    def __len__(self) -> int:
        return sum(c.msgcount for c in self.connections)

    def messages(self) -> Iterator[tuple[int, Connection, bytes]]:
        """``(index, connection, serialized message)`` for every message of the topic; ``index`` counts from 0."""
        for index, (connection, _, raw) in enumerate(self.reader.messages(connections=self.connections)):
            yield index, connection, raw

    def deserialize(self, connection: Connection, raw: bytes) -> Any:
        """The message of ``raw``, a dataclass of the message type of ``connection``."""
        return self.reader.deserialize(raw, connection.msgtype)


def header_stamp(raw: bytes) -> tuple[int, int]:
    """``(sec, nanosec)`` of the header stamp of a serialized ROS 1 message that starts with a std_msgs/Header
    (seq, then the stamp), read without deserializing the rest of the message."""
    _, sec, nanosec = struct.unpack_from("<III", raw, 0)
    return sec, nanosec


def point_cloud_xyz(message: Any) -> np.ndarray:
    """x, y, z of every point of a sensor_msgs/PointCloud2, float32 (N, 3), in the order of the message."""
    fields = {field.name: field for field in message.fields}
    for name in "xyz":
        if name not in fields or fields[name].datatype != FLOAT32 or fields[name].count != 1:
            raise ValueError(f"PointCloud2 without a float32 field '{name}'")
    count = message.width * message.height
    if message.row_step != message.width * message.point_step or len(message.data) < count * message.point_step:
        raise ValueError("PointCloud2 with padded rows is not supported")
    order = ">" if message.is_bigendian else "<"
    layout = np.dtype({"names": list("xyz"), "formats": [order + "f4"] * 3,
                       "offsets": [fields[name].offset for name in "xyz"], "itemsize": message.point_step})
    points = np.frombuffer(memoryview(message.data), dtype=layout, count=count)
    return np.column_stack([points[name] for name in "xyz"]).astype(np.float32)
