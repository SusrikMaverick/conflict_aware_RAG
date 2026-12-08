"""Print a script's values beside the numbers the final report quotes, and decide the
exit status of its --check. Used by reports/report_stats.py and by
analysis/ramdocs_72b_tests.py, analysis/call_accounting.py and
analysis/analysis_E_evidence_map.py.

A value is compared as the report prints it, so the caller formats its own value at
the report's precision. A known difference gives the value this repository produces
and the reason it differs from the report's; at that value it is not a mismatch.
"""

import collections


class Report:
    def __init__(self):
        self.counts = collections.Counter()

    def value(self, label, ours, quoted, where, known=None):
        """ours and quoted as printed; where: the report's LaTeX label (or abstract);
        known: (the value this repository gives, why the report's differs)."""
        if ours == quoted:
            status, count = "equal", "equal"
        elif known is not None and ours == known[0]:
            status, count = f"differs as known: {known[1]}", "differ as known"
        else:
            status, count = "MISMATCH", "mismatched"
        self.counts[count] += 1
        print(f"  {label}: {ours} | report, {where}: {quoted} | {status}")

    def skip(self, label, quoted, where, why):
        self.counts["skipped"] += 1
        print(f"  {label}: skipped, {why} | report, {where}: {quoted}")

    def close(self, check):
        """Print the counts; return 1 under --check when a value is mismatched."""
        names = ("equal", "differ as known", "skipped", "mismatched")
        print("check: " + ", ".join(f"{self.counts[n]} {n}" for n in names))
        return int(check and self.counts["mismatched"] > 0)
