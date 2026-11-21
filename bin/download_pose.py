import json
import zipfile

from huggingface_hub import hf_hub_download

# 1925299 and 1996435 have pose data
path = hf_hub_download(
    repo_id="SkillCorner/opendata-bodypose",
    filename="raw/1996435.jsonl.zip",
    repo_type="dataset",
)

