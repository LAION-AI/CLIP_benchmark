"""The audio benchmark data (laion/clap-benchmark): each split holds one source dataset in the layout its library
reads, with the audio in WebDataset tars. `materialize` writes that layout back to disk."""

import io
import json
import shutil
import tarfile
import tempfile
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import snapshot_download

REPO = "laion/clap-benchmark"
REVISION = "c3a9ff049e79521e23ec3917432f707011ed0962"
BATCH_ROWS = 256


def prepare(subset, split, root):
    """The source dataset of a split, written once to `root/<subset>/<split>` (downloaded when missing)."""
    tree = Path(root) / subset / split
    if not tree.exists():
        tree.parent.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=[f"{subset}/{split}/*"])
        temporary = Path(tempfile.mkdtemp(prefix=f".{split}.", dir=tree.parent))
        materialize(Path(path) / subset / split, temporary)
        try:
            temporary.rename(tree)
        except OSError:  # another worker of --distributed wrote it first
            assert tree.exists(), tree
            shutil.rmtree(temporary)
    return tree


def samples(tars):
    """(key, {extension: bytes}) for every sample of the tars, in order."""
    for path in tars:
        with tarfile.open(path) as tar:
            members = ((member.name.split(".", 1), tar.extractfile(member).read()) for member in tar if member.isfile())
            for key, group in groupby(members, key=lambda item: item[0][0]):
                yield key, {extension: data for (_, extension), data in group}


def audio_value(meta, data):
    """A Parquet audio cell: encoded bytes as stored, or (BirdSet) the float32 waveform of the stored ogg file."""
    if meta.pop("waveform", False):
        waveform, sample_rate = sf.read(io.BytesIO(data), dtype="float32")
        if waveform.ndim == 2:  # a few BirdSet files are stereo: MSEB's waveforms are the channel mean
            waveform = waveform.mean(axis=1)
        return {**meta, "waveform": waveform, "sample_rate": sample_rate}
    return {**meta, "bytes": data}


def audio_array(values, field_type):
    if "waveform" not in [field.name for field in field_type]:
        return pa.array(values, type=field_type)
    offsets = np.cumsum([0] + [len(value["waveform"]) for value in values])
    waveforms = pa.LargeListArray.from_arrays(offsets, np.concatenate([value["waveform"] for value in values]))
    rates = pa.array([value["sample_rate"] for value in values], type=field_type.field("sample_rate").type)
    return pa.StructArray.from_arrays([waveforms, rates], fields=list(field_type))


class ParquetRebuilder:
    """Writes the rows of one Parquet file, in order, with its original schema."""

    def __init__(self, path, schema, audio_columns):
        self.path, self.schema, self.audio_columns, self.rows, self.count = path, schema, audio_columns, [], 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = pq.ParquetWriter(path, schema)

    def add(self, row):
        self.rows.append(row)
        self.count += 1
        if len(self.rows) == BATCH_ROWS:
            self.flush()

    def flush(self):
        columns = [(audio_array if field.name in self.audio_columns else pa.array)(
            [row[field.name] for row in self.rows], field.type) for field in self.schema]
        self.writer.write_table(pa.Table.from_arrays(columns, schema=self.schema))
        self.rows = []

    def close(self):
        self.flush()
        self.writer.close()


def materialize(split_dir, tree):
    """Write the source dataset of a split (its `files/`, the audio files and the Parquet files of its tars) to `tree`."""
    split_dir, tree = Path(split_dir), Path(tree)
    for path in sorted((split_dir / "files").rglob("*")):
        if path.is_file():
            (tree / path.relative_to(split_dir / "files")).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, tree / path.relative_to(split_dir / "files"))
    schemas = {path.relative_to(split_dir / "schemas").as_posix(): pq.read_schema(path)
               for path in (split_dir / "schemas").rglob("*.parquet")}
    written, parquet = set(), None
    for key, members in samples(sorted(split_dir.glob("*.tar"))):
        meta = json.loads(members.pop("json"))
        assert meta["__key__"] == key, (meta["__key__"], key)
        if "row" not in meta:  # an audio file
            (member, data), = members.items()
            target = tree / meta["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if member == "audio.flac" and target.suffix == ".wav":  # stored as FLAC, written back as 16-bit PCM WAV
                audio, sample_rate = sf.read(io.BytesIO(data), dtype="int16")
                sf.write(target, audio, sample_rate, subtype="PCM_16")
            else:
                target.write_bytes(data)
            continue
        audio = {extension.split(".")[0]: data for extension, data in members.items()}
        if parquet is None or parquet.path != tree / meta["file"]:
            if parquet is not None:
                parquet.close()
            assert meta["file"] not in written, meta["file"]
            written.add(meta["file"])
            parquet = ParquetRebuilder(tree / meta["file"], schemas[meta["file"]], set(meta["audio"]))
        assert meta["row"] == parquet.count and set(audio) <= parquet.audio_columns, (meta, parquet.count)
        row = meta["columns"]
        for column, data in audio.items():
            row[column] = audio_value(row[column], data)
        parquet.add(row)
    if parquet is not None:
        parquet.close()
    assert written == set(schemas), set(schemas) - written
