"""
Utilities for reading/writing .fbin and .ibin files
used by ParlayANN.

.fbin format:
  - 8-byte header: [num_points (uint32), num_dimensions (uint32)]
  - Followed by num_points * num_dimensions float32 values

.ibin format:
  - Same layout but int32 instead of float32
"""

import numpy as np
import struct
from pathlib import Path


def write_fbin(path: str, vectors: np.ndarray) -> None:
    """Write float32 vectors to .fbin format.

    Args:
        path: Output file path
        vectors: Array of shape (n, d), dtype will be cast to float32
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    n, d = vectors.shape
    with open(path, 'wb') as f:
        f.write(struct.pack('<II', n, d))
        f.write(vectors.tobytes())
    print(f"  Wrote {path}: {n} vectors, {d} dimensions, "
          f"{Path(path).stat().st_size / 1024:.1f} KB")


def read_fbin(path: str) -> np.ndarray:
    """Read float32 vectors from .fbin format.

    Returns:
        Array of shape (n, d), dtype float32
    """
    with open(path, 'rb') as f:
        n, d = struct.unpack('<II', f.read(8))
        vectors = np.frombuffer(f.read(n * d * 4), dtype=np.float32)
    return vectors.reshape(n, d)


def write_ibin(path: str, indices: np.ndarray) -> None:
    """Write int32 indices to .ibin format.

    Args:
        path: Output file path
        indices: Array of shape (n, k), dtype will be cast to int32
    """
    indices = np.ascontiguousarray(indices, dtype=np.int32)
    n, k = indices.shape
    with open(path, 'wb') as f:
        f.write(struct.pack('<II', n, k))
        f.write(indices.tobytes())
    print(f"  Wrote {path}: {n} queries, {k} neighbors")


def read_ibin(path: str) -> np.ndarray:
    """Read int32 indices from .ibin format.

    Returns:
        Array of shape (n, k), dtype int32
    """
    with open(path, 'rb') as f:
        n, k = struct.unpack('<II', f.read(8))
        indices = np.frombuffer(f.read(n * k * 4), dtype=np.int32)
    return indices.reshape(n, k)


def describe_fbin(path: str) -> dict:
    """Read header of .fbin file and return metadata without loading data."""
    with open(path, 'rb') as f:
        n, d = struct.unpack('<II', f.read(8))
    file_size = Path(path).stat().st_size
    expected_size = 8 + n * d * 4
    return {
        'n': n, 'd': d,
        'file_size': file_size,
        'expected_size': expected_size,
        'valid': file_size == expected_size
    }


if __name__ == '__main__':
    # Quick self-test
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        # Test fbin
        v = np.random.randn(100, 16).astype(np.float32)
        p = os.path.join(tmp, 'test.fbin')
        write_fbin(p, v)
        v2 = read_fbin(p)
        assert np.allclose(v, v2), "fbin round-trip failed"
        info = describe_fbin(p)
        assert info['n'] == 100 and info['d'] == 16 and info['valid']

        # Test ibin
        idx = np.random.randint(0, 100, (50, 10)).astype(np.int32)
        p2 = os.path.join(tmp, 'test.ibin')
        write_ibin(p2, idx)
        idx2 = read_ibin(p2)
        assert np.array_equal(idx, idx2), "ibin round-trip failed"

        print("All fbin_utils self-tests passed!")
