"""Finding a run by its tag (selfimprove/runs.py).

Run ids are ``<date>_<tag>`` or ``<date>_<HHMMSS>_<tag>``; a tag that ends with another tag must
not be found for the shorter one.
"""

import pytest
from selfimprove.runs import find_run


def test_find_run_matches_the_whole_tag(tmp_path):
    for name in ("2026-10-06_215003_dry_r0_soe_s233", "2026-10-06_r0_soe_s233", "2026-10-06_r0_soe_s2333"):
        (tmp_path / name).mkdir()
    assert find_run(tmp_path, "r0_soe_s233").name == "2026-10-06_r0_soe_s233"
    assert find_run(tmp_path, "dry_r0_soe_s233").name == "2026-10-06_215003_dry_r0_soe_s233"
    with pytest.raises(FileNotFoundError):
        find_run(tmp_path, "r0_soe_s2")
    (tmp_path / "2026-10-07_r0_soe_s233").mkdir()
    with pytest.raises(FileNotFoundError):
        find_run(tmp_path, "r0_soe_s233")
