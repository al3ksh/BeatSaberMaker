import calendar
import json
import re
from pathlib import Path

MANIFEST = Path(__file__).parents[2] / "packaging" / "tools.json"


def test_ffmpeg_is_pinned_to_a_month_end_build():
    """FFmpeg-Builds deletes daily builds after two weeks; the last one of a month stays two years."""
    url = json.loads(MANIFEST.read_text(encoding="utf-8"))["ffmpeg_lgpl"]["url"]
    year, month, day = map(int, re.search(r"/autobuild-(\d{4})-(\d\d)-(\d\d)-", url).groups())
    assert day == calendar.monthrange(year, month)[1], url
    assert "-win64-lgpl-" in url and "shared" not in url
