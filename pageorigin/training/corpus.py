"""Whole-export arithmetic and published calibration corpus."""
from pageorigin.contracts import MAX_ROWS


def workload_records(count=MAX_ROWS):
    """Deterministic jointly representable scores with both byte endpoints occupied."""
    if not 1 <= count <= MAX_ROWS:
        raise ValueError('workload count outside row limit')
    for index in range(count):
        value = index % 256 - 100
        quotient, remainder = divmod(value, 7)
        yield {
            'id': f'r{index:04d}',
            'features': [quotient, remainder, 12, -4],
            'weights': [7, 1, 1, 3],
        }


def expected_workload(count=MAX_ROWS):
    return {f'r{index:04d}': index % 256 - 100 for index in range(count)}
