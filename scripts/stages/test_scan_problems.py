"""Offline replay of the trusted GitHub snapshots and one-file publication."""
import base64
import unittest
from unittest.mock import patch

from check import CASES, active_case_set, development_cases
from problems import parse_problems, snapshot
from scan_problems import LEGACY, publish, report, scan


def pull(num, op, entries, route="OpenTileIR", merged="2026-12-30T12:00:00Z"):
    return dict(number=num, mergedAt=merged, isDraft=False, headRefName="submit/test",
                mergeCommit=dict(oid="a"*40, messageHeadline=f"ops({op}): optimization (#{num})",
                                 messageBody=snapshot(route, entries)))


class ScanTest(unittest.TestCase):
    def test_latest_by_merge_time_per_route_and_open_is_not_evidence(self):
        issue = ["分桶统计", "已复现", "算子级", "多次重复扫描", "分块没有改善", "验证分桶计数"]
        a, b = "AmaxFwdOp", "TopKMaskFwdOp"
        prs = [pull(200, a, [issue]), pull(201, b, [issue]), pull(202, a, [issue]),
               pull(203, a, [issue], "AscendNPU-IR"), pull(204, a, [issue], merged=None),
               dict(pull(205, a, [issue], merged=None), isDraft=True)]
        text = report(*scan(prs), {})
        self.assertIn("共性评估 **1** 组", text)
        self.assertIn("共用原语", text)
        self.assertIn("在审 **1** 项", text)
        self.assertNotIn("#200", text)
        self.assertNotIn("#205", text)
        prs.append(pull(199, b, [], merged="2026-12-31T00:00:00Z"))
        text = report(*scan(prs), {})
        self.assertIn("共性评估 **0** 组", text)
        self.assertNotIn("#201", text)
        self.assertIn("#203", text)
        prs.append(pull(206, b, [[issue[0], "待验证", *issue[2:]]], merged="2027-01-01T00:00:00Z"))
        self.assertIn("共性评估 **0** 组", report(*scan(prs), {}))

    def test_versioned_snapshot_loads_its_registered_cases(self):
        op = "RoPEFwdOp"
        case_set = active_case_set(op)
        cid = next(iter(development_cases(op, case_set)))
        self.assertNotIn(cid, CASES[op])
        issue = ["并行调度", "待验证", cid, "尾波尚待定位", "保留原始时延", "核对分块策略"]
        pr = pull(301, op, [])
        pr["mergeCommit"]["messageBody"] = snapshot("OpenTileIR", [issue], case_set=case_set)
        self.assertEqual(scan([pr])[0]["OpenTileIR", op], (301, [issue], False))

    def test_historical_leads_are_valid_linked_separate_and_retirable(self):
        prs = []
        for n, old in LEGACY.items():
            op = old["operator"]
            self.assertEqual(parse_problems(snapshot(old["route"], old["items"]), CASES[op]), old["items"])
            pr = pull(int(n), op, [], merged="2026-12-29T00:00:00Z")
            pr["mergeCommit"].update(oid=old["commit"], messageBody="Old summary")
            prs.append(pr)
        text = report(*scan(prs), {"same": ["TopKMaskFwdOp", "GemmFwdOp"]})
        self.assertIn("共性评估 **0** 组", text)
        self.assertIn("2 个算子附相同", text)
        self.assertIn("#151", text)
        self.assertIn("历史 PR 中相似的现象", text)
        self.assertIn("OpenTileIR · 归约", text)
        prs.append(pull(301, "PagedKVCacheWriteFwdOp", []))
        self.assertNotIn("#151", report(*scan(prs), {}))

    @patch("scan_problems.subprocess.check_output", return_value=b"mock-oid\n")
    @patch("scan_problems.api")
    def test_publish_only_problems_and_skip_unchanged(self, api, hash_object):
        path = "reports/problems.md"
        data = "汇总\n"
        sha = "mock-oid"
        api.side_effect = [[], {"content": {"sha": sha, "html_url": "link"}}, [{"path": path, "sha": sha}]]
        publish(data)
        publish(data)
        hash_object.assert_called_with(["git", "hash-object", "--stdin"], input=data.encode())
        self.assertEqual(api.call_count, 3)
        write = api.call_args_list[1]
        self.assertEqual(write.args, ("contents/" + path, "PUT"))
        self.assertEqual(write.kwargs["branch"], "stage-reports")
        self.assertEqual(base64.b64decode(write.kwargs["content"]).decode(), data)
