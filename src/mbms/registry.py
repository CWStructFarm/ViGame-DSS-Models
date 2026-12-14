"""Bo quan tri vong doi, phien ban va tu dong kich hoat tai huan luyen (MBMS Registry)."""
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd


class ModelRegistryManager:
    """Quan ly danh muc mo hinh, luu lich su chi so va quyet dinh tai huan luyen."""

    def __init__(self, registry_path: str = "config/model_registry.json"):
        self.registry_path = Path(registry_path)
        if self.registry_path.exists():
            self.data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        else:
            self.data = {"subsystem": "MBMS", "models": []}

    def get_model_entry(self, model_id: str) -> dict:
        for m in self.data.get("models", []):
            if m["model_id"] == model_id:
                return m
        entry = {"model_id": model_id, "baseline_metrics": {}, "latest_metrics": {}, "status": "NEW"}
        self.data.setdefault("models", []).append(entry)
        return entry

    def record_training_run(self, run_id: str, ob_version: str, feats_count: int) -> None:
        """Ghi nhan moc phien ban OB Update sau khi huan luyen xong."""
        self.data["last_train_run_id"] = run_id
        self.data["last_trained_ob_version"] = ob_version
        self.data["feature_count"] = int(feats_count)
        for m in self.data.get("models", []):
            m["status"] = "TRAINED_PENDING_AUDIT"

    def check_retrain_trigger(self, campaign_cfg: dict) -> tuple[bool, list[str]]:
        """Kiem tra dieu kien tu dong tai huan luyen: Model/Concept Drift hoac Garena OB Update."""
        reasons = []
        lc = campaign_cfg.get("mbms_lifecycle", {})
        curr_ob = str(lc.get("garena_ob_version", ""))
        trained_ob = str(self.data.get("last_trained_ob_version") or "")

        if lc.get("auto_retrain_on_ob_update", True) and curr_ob and trained_ob and curr_ob != trained_ob:
            reasons.append(f"Garena phat hanh ban cap nhat moi ({trained_ob} -> {curr_ob})")

        if self.data.get("global_health_status") == "RETRAIN_REQUIRED":
            reasons.append("MBMS phat hien Model/Concept Drift vuot nguong cho phep")

        return len(reasons) > 0, reasons

    def update_model_metrics(
        self,
        model_id: str,
        metrics: dict,
        drift_health: dict | None = None,
        set_as_baseline: bool = False,
    ) -> dict:
        entry = self.get_model_entry(model_id)
        clean_metrics = {k: round(float(v), 6) for k, v in metrics.items() if isinstance(v, (int, float))}
        entry["latest_metrics"] = clean_metrics

        if set_as_baseline or not entry.get("baseline_metrics"):
            entry["baseline_metrics"] = dict(clean_metrics)

        if drift_health is not None:
            entry["drift_status"] = drift_health.get("overall_status", "STABLE")
            if drift_health.get("overall_status") == "RETRAIN_REQUIRED":
                entry["status"] = "RETRAIN_REQUIRED"
            elif drift_health.get("overall_status") == "WARNING_DRIFT":
                entry["status"] = "WARNING_DRIFT"
            else:
                entry["status"] = "ACTIVE_HEALTHY"
        else:
            entry["status"] = "ACTIVE_HEALTHY"

        return entry

    def save(self, audit_out_path: str = "reports/mbms_audit.json") -> Path:
        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        self.data["last_updated"] = now_iso

        statuses = [m.get("status", "") for m in self.data.get("models", [])]
        if "RETRAIN_REQUIRED" in statuses:
            self.data["global_health_status"] = "RETRAIN_REQUIRED"
        elif "WARNING_DRIFT" in statuses:
            self.data["global_health_status"] = "WARNING_DRIFT"
        else:
            self.data["global_health_status"] = "HEALTHY"

        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

        audit_file = Path(audit_out_path)
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        audit_file.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        return audit_file

    def to_log_dataframe(self, run_id: str) -> pd.DataFrame:
        rows = []
        ts = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        for m in self.data.get("models", []):
            rows.append({
                "run_id": run_id,
                "logged_at": ts,
                "ob_version": self.data.get("last_trained_ob_version", ""),
                "model_id": m.get("model_id"),
                "model_group": m.get("group", ""),
                "status": m.get("status", ""),
                "drift_status": m.get("drift_status", ""),
                "metrics_json": json.dumps(m.get("latest_metrics", {}), ensure_ascii=False),
            })
        return pd.DataFrame(rows)