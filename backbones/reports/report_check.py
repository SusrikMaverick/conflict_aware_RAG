"""Print a script's values beside the numbers the final report quotes, and decide the
exit status of its --check. Used by reports/report_stats.py and by
analysis/ramdocs_72b_tests.py, analysis/call_accounting.py and
analysis/analysis_E_evidence_map.py.

A value is compared as the report prints it, so the caller formats its own value at
the report's precision.
"""

import collections


class Report:
    def __init__(self):
        self.counts = collections.Counter()

    def value(self, label, ours, quoted, where):
        """ours and quoted as printed; where: the report's LaTeX label, or abstract."""
        if ours == quoted:
            status, count = "equal", "equal"
        else:
            status, count = "MISMATCH", "mismatched"
        self.counts[count] += 1
        print(f"  {label}: {ours} | report, {where}: {quoted} | {status}")

    def skip(self, label, quoted, where, why):
        self.counts["skipped"] += 1
        print(f"  {label}: skipped, {why} | report, {where}: {quoted}")

    def close(self, check):
        """Print the counts; return 1 under --check when a value is mismatched."""
        names = ("equal", "skipped", "mismatched")
        print("check: " + ", ".join(f"{self.counts[n]} {n}" for n in names))
        return int(check and self.counts["mismatched"] > 0)
