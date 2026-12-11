# Written with the help of Claude Code (Anthropic) and Claude, at the author's request:
# download the market file from Hugging Face. The author chose the method, reviewed the code
# and ran it.

import duckdb
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="SII-WANGZJ/Polymarket_data",
    filename="markets.parquet",
    repo_type="dataset",
    local_dir="data",
)

# Count markets without loading the whole file into memory
print(duckdb.sql(f"SELECT COUNT(*) AS n_markets FROM '{path}'"))