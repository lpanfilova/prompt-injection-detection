"""Read projected upstream Parquet columns with bounded parallel range requests."""

from concurrent.futures import ThreadPoolExecutor

from fsspec.parquet import open_parquet_file
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq


class RangeFileSystem(HfFileSystem):
    """Implement fsspec's ordered range interface with twelve network workers."""

    def cat_ranges(self, paths, starts, ends, max_gap=None, on_error="return", **kwargs):
        """Fetch independent, planner-merged ranges without serial network latency."""
        if max_gap is not None:
            raise NotImplementedError("Merge ranges with the Parquet planner")
        starts = starts if isinstance(starts, list) else [starts] * len(paths)
        ends = ends if isinstance(ends, list) else [ends] * len(paths)
        if len(paths) != len(starts) or len(paths) != len(ends):
            raise ValueError("Mismatched range lengths")

        def read_range(item):
            """Fetch one planned range, honoring fsspec's error policy."""
            try:
                path, start, end = item
                return self.cat_file(path, start=start, end=end, **kwargs)
            except Exception as exc:
                if on_error == "return":
                    return exc
                raise

        with ThreadPoolExecutor(max_workers=12) as pool:
            return list(pool.map(read_range, zip(paths, starts, ends)))


def read_columns(fs, path, columns):
    """Decode only explicitly selected columns; refuse the screenshot column."""
    if not columns or "screenshot" in columns:
        raise ValueError("Explicit text/metadata projection required; no screenshots")
    with open_parquet_file(path, fs=fs, columns=columns, engine="pyarrow",
                           max_gap=64_000, strict=True) as handle:
        return pq.ParquetFile(handle, pre_buffer=False).read(columns=columns, use_threads=False)
