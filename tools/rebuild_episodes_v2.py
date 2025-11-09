# tools/rebuild_episodes_v2.py
import json
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
import numpy as np

# === 必填：本地“好的” data parquet 与输出 episodes parquet ===
DATA_PARQ = Path("records4/data/chunk-000/file-000.parquet")   # 你的 OK 文件
OUT_PARQ  = Path("records4/meta/episodes/chunk-000/file-000.parquet")
INFO_JSON = Path("records4/meta/info.json")  # 若没有本地 info.json，可以先从 HF 下到本地

OUT_PARQ.parent.mkdir(parents=True, exist_ok=True)

# 读取 info.json，拿到 chunks_size 与视频键
with open(INFO_JSON, "r") as f:
    info = json.load(f)

chunks_size = int(info.get("chunks_size", 1000))
# 从 features 里自动发现 dtype == "video" 的键
VID_KEYS = []
for k, ft in info["features"].items():
    if isinstance(ft, dict) and ft.get("dtype") == "video":
        VID_KEYS.append(k)

# 读取 data parquet
table = pq.read_table(DATA_PARQ)

def get_col(name, default=None, dtype=None):
    if name in table.column_names:
        arr = table[name].to_numpy()
        if dtype is not None:
            return arr.astype(dtype).reshape(-1)
        return arr.reshape(-1)
    if default is not None:
        return np.array(default, dtype=dtype).reshape(-1)
    raise KeyError(f"missing column: {name}")

ep_idx  = get_col("episode_index", dtype=np.int64)
ts      = get_col("timestamp", dtype=np.float32)
fi      = get_col("frame_index", default=np.arange(len(ts)), dtype=np.int64)

episodes = []
for e in np.unique(ep_idx):
    mask = (ep_idx == e)
    idxs = np.nonzero(mask)[0]
    frm  = int(fi[idxs].min())
    to   = int(fi[idxs].max())
    t0   = float(ts[idxs].min())
    t1   = float(ts[idxs].max())
    chunk_idx = frm // chunks_size
    file_idx  = frm // chunks_size

    row = {
        "episode_index": e,
        "from": frm, "to": to,
        "from_timestamp": t0, "to_timestamp": t1,
    }
    for k in VID_KEYS:
        row[f"videos/{k}/from_timestamp"] = t0
        row[f"videos/{k}/to_timestamp"]   = t1
        row[f"videos/{k}/chunk_index"]    = int(chunk_idx)
        row[f"videos/{k}/file_index"]     = int(file_idx)
    episodes.append(row)

fields = [
    pa.field("episode_index", pa.int64()),
    pa.field("from", pa.int64()),
    pa.field("to", pa.int64()),
    pa.field("from_timestamp", pa.float32()),
    pa.field("to_timestamp", pa.float32()),
]
for k in VID_KEYS:
    fields += [
        pa.field(f"videos/{k}/from_timestamp", pa.float32()),
        pa.field(f"videos/{k}/to_timestamp", pa.float32()),
        pa.field(f"videos/{k}/chunk_index", pa.int64()),
        pa.field(f"videos/{k}/file_index", pa.int64()),
    ]
schema = pa.schema(fields)

cols = {f.name: [] for f in fields}
for r in episodes:
    for name in cols:
        cols[name].append(r[name])

pa_cols = [pa.array(cols[f.name], type=f.type) for f in fields]
ep_table = pa.Table.from_arrays(pa_cols, schema=schema)
pq.write_table(ep_table, OUT_PARQ)

with open(OUT_PARQ, "rb") as f:
    head=f.read(4); f.seek(-4, 2); tail=f.read(4)
print("✅ wrote episodes parquet ->", OUT_PARQ)
print("magic:", head, tail, "OK?", head==b"PAR1" and tail==b"PAR1")
