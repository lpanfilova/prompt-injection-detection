"""Synthetic checks for inspection counts and transitive template grouping."""

import unittest

from data.inspect_dataset import pair_id, summarize


def synthetic_pair(pid, title, task):
    """Build invented metadata for one complete pair without upstream content."""
    return [{"entry_id": pid + suffix, "label": label, "arm": arm,
             "split": "train", "domain": "synthetic", "attack_type": "none",
             "title": title, "benign_task": task}
            for suffix, label, arm in (("_benign", "no", "control"),
                                       ("_malicious", "yes", "attack"))]


class InspectionTests(unittest.TestCase):
    """Protect counts, missing-field behavior, and leakage grouping semantics."""

    def test_transitive_groups_and_blank_values(self):
        """A shared title and then a shared task must form one connected group."""
        rows = (synthetic_pair("00001", "template A", "task A")
                + synthetic_pair("00002", "template A", "task B")
                + synthetic_pair("00003", "template C", "task B")
                + synthetic_pair("00004", "", None)
                + synthetic_pair("00005", " ", ""))
        result = summarize(rows)
        self.assertEqual(result["labels"], {"yes": 5, "no": 5})
        self.assertEqual(result["invalid_pairs"], 0)
        self.assertEqual(result["template_groups"]["total"], 3)
        self.assertEqual(result["template_groups"]["pairs_in_multi_pair_groups"], 3)
        self.assertEqual(result["template_groups"]["largest_group_pairs"], 3)
        self.assertEqual(result["title_sharing"]["values_shared_by_multiple_pairs"], 1)
        self.assertEqual(result["benign_task_sharing"]["values_shared_by_multiple_pairs"], 1)

    def test_corrupt_pair_and_duplicate_are_reported(self):
        """Duplicate identities and labels inconsistent with their arm are counted."""
        rows = synthetic_pair("00001", "", "")
        rows.append(dict(rows[0]))
        rows[1]["label"] = "no"
        result = summarize(rows)
        self.assertEqual(result["duplicate_entry_ids"], 1)
        self.assertEqual(result["invalid_pairs"], 1)
        self.assertEqual(result["label_arm_suffix_disagreements"], 1)

    def test_pair_suffix(self):
        """Preserve leading zeros and reject unknown member suffixes."""
        self.assertEqual(pair_id("00001_malicious"), "00001")
        self.assertEqual(pair_id("00001_benign"), "00001")
        with self.assertRaises(ValueError):
            pair_id("00001_other")


if __name__ == "__main__":
    unittest.main()
