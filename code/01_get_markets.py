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