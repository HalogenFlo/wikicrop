"""Stage 4: Hàng đợi phân loại kiểm duyệt 3 cấp (Tier 1 Auto-Fix, Tier 2 Clustered Review, Tier 3 Blocking HITL)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TriageQueue:
    """Quản lý 3 luồng xử lý cảnh báo chất lượng với log kiểm toán."""

    tier1_auto_fixes: list[dict[str, Any]] = field(default_factory=list)
    tier2_clusters: list[dict[str, Any]] = field(default_factory=list)
    tier3_blocking: list[dict[str, Any]] = field(default_factory=list)

    def add(self, item: dict[str, Any]) -> None:
        tier = item.get("tier", "tier3_blocking")
        if tier == "tier1_auto":
            self.tier1_auto_fixes.append(item)
        elif tier == "tier2_clustered":
            self.tier2_clusters.append(item)
        else:
            self.tier3_blocking.append(item)

    def extend(self, items: list[dict[str, Any]]) -> None:
        for it in items:
            self.add(it)

    def export(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": {
                "tier1_auto_fixes": len(self.tier1_auto_fixes),
                "tier2_clusters": len(self.tier2_clusters),
                "tier3_blocking": len(self.tier3_blocking),
            },
            "tier1_auto_fixes": self.tier1_auto_fixes,
            "tier2_clusters": self.tier2_clusters,
            "tier3_blocking": self.tier3_blocking,
        }
        target = out_dir / "triage_report.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target
