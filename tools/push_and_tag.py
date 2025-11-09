# tools/push_and_tag.py
from huggingface_hub import HfApi
api = HfApi()
repo = "Beyond1231/franka_sim_pick_lift_8"

api.upload_file(
    path_or_fileobj="records4/meta/episodes/chunk-000/file-000.parquet",
    path_in_repo="meta/episodes/chunk-000/file-000.parquet",
    repo_id=repo, repo_type="dataset",
)
api.create_tag(repo_id=repo, repo_type="dataset", tag="v_fix_meta2")
print("✅ uploaded & tagged v_fix_meta2")
