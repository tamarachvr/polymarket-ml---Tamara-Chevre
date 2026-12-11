# Written with the help of Claude Code (Anthropic) and Claude, at the author's request:
# aggregate the remote trades file into one row per market and day with DuckDB. The author
# chose the method, reviewed the code and ran it.

import sys
import tempfile
import time
from pathlib import Path

import duckdb

# Usage:
#   (python main.py full runs the two full runs below)
#   python code/03_get_prices.py test   -> quick test on the first million trades
#   python code/03_get_prices.py        -> full run on all trades (about 9 minutes)
#   python code/03_get_prices.py v2     -> full run on the v2 market list (step 7 of 02_explore.ipynb)
MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
TEST = MODE == "test"
V2 = MODE == "v2"

SOURCE = "hf://datasets/SII-WANGZJ/Polymarket_data/quant.parquet"
trades = f"(SELECT * FROM '{SOURCE}' LIMIT 1000000)" if TEST else f"'{SOURCE}'"
if TEST:
    output = "data/daily_prices_test.parquet"
elif V2:
    output = "data/daily_prices_v2.parquet"
else:
    output = "data/daily_prices.parquet"
markets_file = "data/markets_filtered_v2.csv" if V2 else "data/markets_filtered.csv"

# In test mode, keep all markets of the sample; in the full run, keep only our filtered markets
join = "" if TEST else "JOIN markets AS m ON CAST(q.market_id AS VARCHAR) = m.market_id"

start = time.time()
con = duckdb.connect()

# Use the Hugging Face login saved by "hf auth login" (no token is written in the code)
con.sql("CREATE SECRET hf (TYPE huggingface, PROVIDER credential_chain)")

# Limit memory use and write temporary files outside the project folder
con.sql("SET memory_limit = '4GB'")
temp_dir = (Path(tempfile.gettempdir()) / "duckdb_tmp").as_posix()  # system temporary folder, on any OS
con.sql(f"SET temp_directory = '{temp_dir}'")
con.sql("SET preserve_insertion_order = false")

# Trade timestamps are converted to calendar days in Zurich time (the time zone of the machine
# where the data were first extracted), so that the result does not depend on the computer used
con.sql("SET TimeZone = 'Europe/Zurich'")

# Hugging Face limits the number of requests (5,000 per 5 minutes): use fewer threads,
# and wait and retry instead of stopping when the limit is reached (HTTP 429)
con.sql("SET threads = 2")
con.sql("SET http_retries = 30")
con.sql("SET http_retry_backoff = 1.5")
con.sql("SET http_retry_throttled_wait_ms = 20000")
con.sql("SET http_retry_quota_throttled = false")

# Markets kept after filtering (see 02_explore.ipynb)
con.sql(f"""
    CREATE TABLE markets AS
    SELECT DISTINCT CAST(id AS VARCHAR) AS market_id
    FROM read_csv_auto('{markets_file}', all_varchar = true)
""")

# Read the remote trades and keep one row per market and per day
con.sql(f"""
    COPY (
        SELECT
            CAST(q.market_id AS VARCHAR)            AS market_id,
            CAST(to_timestamp(q.timestamp) AS DATE) AS day,
            arg_max(q.price, q.timestamp)           AS last_price,
            SUM(q.usd_amount)                       AS usd_volume,
            COUNT(*)                                AS n_trades,
            COUNT(DISTINCT q.taker)                 AS n_traders,
            SUM(CASE WHEN q.maker = q.taker THEN q.usd_amount ELSE 0 END) AS self_trade_volume
        FROM {trades} AS q
        {join}
        GROUP BY 1, 2
    ) TO '{output}' (FORMAT parquet, COMPRESSION zstd)
""")

print(f"Done in {(time.time() - start) / 60:.1f} minutes")
print(con.sql(f"""
    SELECT COUNT(*) AS n_rows, COUNT(DISTINCT market_id) AS n_markets
    FROM '{output}'
"""))