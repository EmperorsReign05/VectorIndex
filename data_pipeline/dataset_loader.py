import urllib.request
import tarfile
import os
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
        raise IOError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_contiguous:
        fv = fv.copy()
    return fv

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
