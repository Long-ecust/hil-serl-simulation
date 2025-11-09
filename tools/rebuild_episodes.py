# tools/rebuild_episodes.py
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
import numpy as np


DATA_PARQ = Path("records4/data/chunk-000/file-000.parquet")   # 你本地已验证 PAR1 的那个
OUT_PARQ  = Path("records4/meta/episodes/chunk-000/file-000.parquet")
OUT_PARQ.parent.mkdir(parents=True, exist_ok=True)

VID_KEYS = ["observation.images.front", "observation.images.wrist"]

table = pq.read_table(DATA_PARQ)

def col(name):  
    return table[name].to_numpy()

ep_idx  = col("episode_index").astype(np.int64).reshape(-1)
ts      = col("timestamp").astype(np.float32).reshape(-1)

if "frame_index" in table.column_names:
    fi  = col("frame_index").astype(np.int64).reshape(-1)
else:
    fi  = np.arange(len(ts), dtype=np.int64)

episodes = []
for e in np.unique(ep_idx):
    mask = (ep_idx == e)
    idxs = np.nonzero(mask)[0]
    frm  = int(fi[idxs].min())
    to   = int(fi[idxs].max())
    t0   = float(ts[idxs].min())
    t1   = float(ts[idxs].max())

    row = {
        "episode_index": e,
        "from": frm, "to": to,
        "from_timestamp": t0, "to_timestamp": t1,
    }
    for k in VID_KEYS:
        row[f"videos/{k}/from_timestamp"] = t0
        row[f"videos/{k}/to_timestamp"]   = t1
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
    ]

schema = pa.schema(fields)

# 构建列数据
columns = {f.name: [] for f in fields}
for r in episodes:
    for name in columns:
        columns[name].append(r[name])

pa_cols = [pa.array(columns[f.name], type=f.type) for f in fields]
ep_table = pa.Table.from_arrays(pa_cols, schema=schema)

pq.write_table(ep_table, OUT_PARQ)
print(f"✅ wrote episodes parquet -> {OUT_PARQ}")
