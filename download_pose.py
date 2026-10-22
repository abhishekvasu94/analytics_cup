import json
import zipfile

from huggingface_hub import hf_hub_download

# 1925299 and 1996435 have pose data
path = hf_hub_download(
    repo_id="SkillCorner/opendata-bodypose",
    filename="raw/1996435.jsonl.zip",
    repo_type="dataset",
)

# with zipfile.ZipFile(path) as z:
    # with z.open("1925299.jsonl") as fh:
        # for line in fh:
            # frame = json.loads(line)
            # for player in frame["player_data"]:
                # if player["joints"]:
                    # ...  # 29 joints, each with xyz and p90_mae_cm

