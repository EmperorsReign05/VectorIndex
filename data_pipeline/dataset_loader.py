import io
import os
import tarfile
import urllib.request
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
SIFTSMALL_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz"

def download_siftsmall():
    os.makedirs(DATA_DIR, exist_ok=True)
    filepath = os.path.join(DATA_DIR, "siftsmall.tar.gz")

    if not os.path.exists(filepath):
        print(f"Downloading {SIFTSMALL_URL}...")
        urllib.request.urlretrieve(SIFTSMALL_URL, filepath)
        print("Download complete.")

    extract_dir = os.path.join(DATA_DIR, "siftsmall")
    if not os.path.exists(extract_dir):
        print("Extracting...")
        with tarfile.open(filepath, "r:gz") as tar:
            tar.extractall(path=DATA_DIR)
        print("Extraction complete.")

def fvecs_read(filename, c_contiguous=True):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0))
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not all(fv.view(np.int32)[:, 0] == dim):
        raise OSError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_contiguous:
        fv = fv.copy()
    return fv

def load_csv_vectors(filepath, delimiter=",", skip_header=True, max_rows=None):
    """Load vectors from a CSV file into a float32 numpy array.

    Handles optional header rows (non-numeric first row), whitespace-delimited
    fallback, and NaN/inf values. Returns shape (N, D).
    """
    with open(filepath, "rb") as f:
        raw = f.read()
    return parse_csv_vectors(raw, delimiter=delimiter, skip_header=skip_header, max_rows=max_rows)

def parse_csv_vectors(data: bytes, delimiter=",", skip_header=True, max_rows=None) -> np.ndarray:
    """Parse CSV bytes into a float32 numpy array of shape (N, D).

    Handles optional header rows (non-numeric first row), whitespace-delimited
    fallback, and NaN/inf values. Returns shape (N, D).
    """
    # Try the requested delimiter first, fall back to whitespace
    vectors = None
    try:
        vectors = np.genfromtxt(io.BytesIO(data), delimiter=delimiter, dtype=np.float32, max_rows=max_rows)
        # Validate: if we got a 1D result but data has multiple lines AND multiple columns,
        # the delimiter was wrong (e.g., whitespace data with comma delimiter)
        if vectors.ndim == 1 and data.count(b"\n") > 1 and vectors.size > 1:
            vectors = None
    except Exception:
        vectors = None

    if vectors is None:
        try:
            vectors = np.genfromtxt(io.BytesIO(data), dtype=np.float32, max_rows=max_rows)
        except Exception:
            return np.zeros((0, 0), dtype=np.float32)

    if vectors is None or vectors.size == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Ensure 2D
    if vectors.ndim == 0:
        vectors = vectors.reshape(1, 1)
    elif vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)

    # Drop header row if first row is entirely non-finite (i.e., text header)
    if skip_header and vectors.shape[0] > 0 and not np.any(np.isfinite(vectors[0])):
        vectors = vectors[1:]
        if vectors.size == 0:
            return np.zeros((0, 0), dtype=np.float32)

    vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.ascontiguousarray(vectors)

def load_siftsmall():
    download_siftsmall()
    base_path = os.path.join(DATA_DIR, "siftsmall")

    xb = fvecs_read(os.path.join(base_path, "siftsmall_base.fvecs"))
    xq = fvecs_read(os.path.join(base_path, "siftsmall_query.fvecs"))

    gt_filename = os.path.join(base_path, "siftsmall_groundtruth.ivecs")
    a = np.fromfile(gt_filename, dtype=np.int32)
    d = a[0]
    gt = a.reshape(-1, 1 + d)[:, 1:].copy()

    return xb, xq, gt

if __name__ == "__main__":
    xb, xq, gt = load_siftsmall()
    print(f"Base vectors: {xb.shape}")
    print(f"Query vectors: {xq.shape}")
    print(f"Ground truth: {gt.shape}")