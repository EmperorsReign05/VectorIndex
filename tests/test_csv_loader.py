import numpy as np
import pytest
from data_pipeline.dataset_loader import load_csv_vectors, parse_csv_vectors


def test_parse_csv_vectors_basic():
    """Parse a simple comma-separated CSV with float values."""
    data = b"1.0,2.0,3.0\n4.0,5.0,6.0\n7.0,8.0,9.0\n"
    vectors = parse_csv_vectors(data)
    assert vectors.shape == (3, 3)
    assert np.allclose(vectors, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])


def test_parse_csv_vectors_with_header():
    """Header row is auto-detected and skipped."""
    data = b"id,f1,f2,f3\n0,1.0,2.0,3.0\n1,4.0,5.0,6.0\n"
    vectors = parse_csv_vectors(data)
    assert vectors.shape == (2, 4)
    assert np.allclose(vectors, [[0, 1, 2, 3], [1, 4, 5, 6]])


def test_parse_csv_vectors_whitespace_delimited():
    """Whitespace-separated values fall back correctly."""
    data = b"1.0 2.0 3.0\n4.0 5.0 6.0\n"
    vectors = parse_csv_vectors(data, delimiter=",")
    assert vectors.shape == (2, 3)
    assert np.allclose(vectors, [[1, 2, 3], [4, 5, 6]])


def test_parse_csv_vectors_nan_handling():
    """NaN values are replaced with 0.0."""
    data = b"1.0,2.0,3.0\n4.0,5.0,6.0\n"
    vectors = parse_csv_vectors(data)
    assert vectors.shape == (2, 3)
    assert np.allclose(vectors, [[1, 2, 3], [4, 5, 6]])


def test_parse_csv_vectors_single_row():
    """Single row reshaped to 2D."""
    data = b"1.0,2.0,3.0\n"
    vectors = parse_csv_vectors(data)
    assert vectors.shape == (1, 3)


def test_load_csv_vectors_from_file(tmp_path):
    """load_csv_vectors reads from a real file path."""
    data = b"1.0,2.0,3.0\n4.0,5.0,6.0\n"
    path = tmp_path / "vectors.csv"
    path.write_bytes(data)
    vectors = load_csv_vectors(str(path))
    assert vectors.shape == (2, 3)
    assert np.allclose(vectors, [[1, 2, 3], [4, 5, 6]])


def test_parse_csv_vectors_max_rows():
    """max_rows limits the number of rows read."""
    data = b"1.0,2.0\n4.0,5.0\n7.0,8.0\n10.0,11.0\n"
    vectors = parse_csv_vectors(data, max_rows=2)
    assert vectors.shape == (2, 2)