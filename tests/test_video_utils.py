"""Tests for timestamp conversion utilities."""

import pytest

from app.video_utils import seconds_to_timestamp, timestamp_to_seconds


# ---------------------------------------------------------------------------
# seconds_to_timestamp
# ---------------------------------------------------------------------------

class TestSecondsToTimestamp:
    def test_basic_minutes_seconds(self):
        assert seconds_to_timestamp(83.5) == "01:23.500"

    def test_basic_minutes_seconds_2(self):
        assert seconds_to_timestamp(191.8) == "03:11.800"

    def test_hours_format(self):
        assert seconds_to_timestamp(3723.2) == "01:02:03.200"

    def test_zero(self):
        assert seconds_to_timestamp(0.0) == "00:00.000"

    def test_negative_clamps_to_zero(self):
        assert seconds_to_timestamp(-5.0) == "00:00.000"

    def test_exactly_one_minute(self):
        assert seconds_to_timestamp(60.0) == "01:00.000"

    def test_exactly_one_hour(self):
        # 3600s should switch to HH:MM:SS.mmm format
        assert seconds_to_timestamp(3600.0) == "01:00:00.000"

    def test_just_under_one_hour(self):
        # 3599.999 should NOT include hours component
        result = seconds_to_timestamp(3599.999)
        assert result.startswith("59:")  # MM:SS.mmm

    def test_millisecond_precision(self):
        assert seconds_to_timestamp(1.001) == "00:01.001"

    def test_sub_second(self):
        assert seconds_to_timestamp(0.5) == "00:00.500"

    def test_large_hours(self):
        result = seconds_to_timestamp(7384.0)  # ~2h 3m 4s
        assert result == "02:03:04.000"


# ---------------------------------------------------------------------------
# timestamp_to_seconds
# ---------------------------------------------------------------------------

class TestTimestampToSeconds:
    # --- Round-trip spec examples ---

    def test_mmss_83(self):
        assert abs(timestamp_to_seconds("01:23.500") - 83.5) < 0.001

    def test_mmss_191(self):
        assert abs(timestamp_to_seconds("03:11.800") - 191.8) < 0.001

    def test_hhmmss_3723(self):
        assert abs(timestamp_to_seconds("01:02:03.200") - 3723.2) < 0.001

    # --- Format variants ---

    def test_bare_seconds_int(self):
        assert timestamp_to_seconds("45") == 45.0

    def test_bare_seconds_float(self):
        assert abs(timestamp_to_seconds("45.750") - 45.75) < 0.001

    def test_mmss_no_ms(self):
        assert timestamp_to_seconds("02:30") == 150.0

    def test_mmss_with_ms(self):
        assert abs(timestamp_to_seconds("02:30.500") - 150.5) < 0.001

    def test_hhmmss_no_ms(self):
        assert timestamp_to_seconds("01:02:03") == 3723.0

    def test_hhmmss_with_ms(self):
        assert abs(timestamp_to_seconds("01:02:03.500") - 3723.5) < 0.001

    def test_zero(self):
        assert timestamp_to_seconds("00:00.000") == 0.0

    # --- Whitespace tolerance ---

    def test_leading_trailing_space(self):
        assert timestamp_to_seconds("  01:23.500  ") == 83.5

    # --- Round-trip consistency ---

    def test_round_trip(self):
        for sec in [0.0, 5.5, 83.5, 191.8, 3723.2, 3600.0]:
            ts = seconds_to_timestamp(sec)
            recovered = timestamp_to_seconds(ts)
            assert abs(recovered - sec) < 0.002, f"Round-trip failed for {sec}: {ts} -> {recovered}"

    # --- Invalid formats ---

    def test_invalid_empty(self):
        with pytest.raises(ValueError):
            timestamp_to_seconds("")

    def test_invalid_letters(self):
        with pytest.raises(ValueError):
            timestamp_to_seconds("abc")

    def test_invalid_extra_colons(self):
        with pytest.raises(ValueError):
            timestamp_to_seconds("01:02:03:04")

    def test_invalid_missing_seconds(self):
        with pytest.raises(ValueError):
            timestamp_to_seconds("01:")
