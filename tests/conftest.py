import os

# Tests use only the in-memory cache unless a test sets up a disk cache itself.
os.environ["KCD2_CACHE_DB"] = "off"
