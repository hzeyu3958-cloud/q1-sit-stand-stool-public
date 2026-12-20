import json

path = "/root/q1-training/q1-sit-stand-stool/logs/stage1b/trials.jsonl"
for line in open(path, encoding="utf-8"):
    if not line.strip():
        continue
    r = json.loads(line)
    q = r.get("quick", {})
    print(
        "t%02d %-28s status=%-9s pass15=%s reach15=%s sit1s=%s med=%s max=%s sup=%s fail=%s"
        % (
            r["trial"],
            r["name"][:26],
            r.get("status"),
            q.get("hold_pass_count"),
            q.get("hold_15s_reached_count"),
            q.get("sit_hold_count"),
            q.get("median_long_max"),
            q.get("max_long_max"),
            q.get("max_support_frac"),
            q.get("failure_reason_counts"),
        )
    )
