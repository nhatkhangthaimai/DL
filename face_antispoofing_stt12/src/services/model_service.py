"""
Model Registry & Safe Checkpoint Loading Service
Validates checkpoint files, architectures, preprocessing, and class mappings
before allowing inference. Never generates fake weights or alters architectures.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import torch

from src.inference import FaceAntiSpoofingPredictor
from src.model import build_model
from src.utils import get_device, load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

CLASS_MAPPING = {0: "LIVE", 1: "SPOOF"}


@dataclass
class ModelSpec:
    model_type: str
    display_name: str
    architecture: str
    dataset: str
    checkpoint_path: Path
    input_spec: str
    num_classes: int
    class_mapping: Dict[int, str]
    preprocessing_spec: str
    thresholds: Dict[str, float]
    checkpoint_exists: bool
    checkpoint_valid: bool
    status_message: str
    checkpoint_meta: Dict[str, Any]


class ModelService:
    """Inspects available models/checkpoints and safely loads FaceAntiSpoofingPredictor."""

    def __init__(self, config: Dict[str, Any], project_root: Path = PROJECT_ROOT):
        self.config = config
        self.project_root = Path(project_root)
        self._predictor: Optional[FaceAntiSpoofingPredictor] = None
        self._active_model_type: Optional[str] = None
        self._load_error: Optional[str] = None
        self._specs_cache: Dict[str, ModelSpec] = {}
        self.refresh_specs()

    def _resolve_checkpoint_path(self, model_type: str) -> Path:
        paths_cfg = self.config.get("paths", {})
        rel_or_abs = paths_cfg.get(
            f"{model_type}_model_path",
            f"checkpoints/best_{model_type}_model.pth",
        )
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.project_root / p
        return p

    def _validate_checkpoint_file(self, model_type: str, ckpt_path: Path) -> Tuple[bool, str, Dict[str, Any]]:
        if not ckpt_path.exists():
            return False, f"Checkpoint file not found: {ckpt_path.name}", {}
        if ckpt_path.stat().st_size == 0:
            return False, f"Checkpoint file is empty: {ckpt_path.name}", {}

        try:
            # Build model without downloading ImageNet weights just to verify checkpoint keys
            test_cfg = dict(self.config)
            model_cfg = dict(self.config.get("model", {}))
            model_cfg["pretrained"] = False
            test_cfg["model"] = model_cfg

            model = build_model(test_cfg, model_type=model_type)
            ckpt = load_checkpoint(str(ckpt_path), model, device="cpu")
            meta: Dict[str, Any] = {}
            if isinstance(ckpt, dict):
                for key in ("epoch", "val_acer", "val_auc", "best_val_acer", "model_type"):
                    if key in ckpt:
                        meta[key] = ckpt[key]
            return True, "Valid checkpoint (architecture & state_dict verified)", meta
        except Exception as exc:
            return False, f"Checkpoint validation failed: {exc}", {}

    def _resolve_dataset_summary(self) -> str:
        """Summarizes active configured/preprocessed dataset(s) without inventing figures."""
        processed_rel = self.config.get("paths", {}).get("processed_dir", "processed")
        meta_path = Path(processed_rel)
        if not meta_path.is_absolute():
            meta_path = self.project_root / meta_path
        meta_csv = meta_path / "metadata.csv"

        if meta_csv.exists():
            try:
                df = pd.read_csv(meta_csv, usecols=lambda c: c in {"split", "dataset_source", "subject_id"})
                total = len(df)
                sources = set()
                if "dataset_source" in df.columns:
                    raw_src = set(df["dataset_source"].dropna().astype(str).unique())
                    if "msu_mfsd" in raw_src:
                        sources.add("MSU-MFSD")
                    if "lcc_fasd" in raw_src:
                        sources.add("LCC-FASD")
                src_label = " + ".join(sorted(sources, reverse=True)) if sources else "MSU-MFSD"
                split_counts = df["split"].value_counts().to_dict() if "split" in df.columns else {}
                tr = int(split_counts.get("train", 0))
                va = int(split_counts.get("val", 0))
                te = int(split_counts.get("test", 0))
                return f"{src_label} ({total:,} frames: {tr:,} train / {va:,} val / {te:,} test)"
            except Exception:
                pass

        lcc_cfg = self.config.get("paths", {}).get("lcc_fasd_dir")
        if lcc_cfg:
            lcc_p = Path(lcc_cfg) if Path(lcc_cfg).is_absolute() else (self.project_root / lcc_cfg)
            if lcc_p.exists():
                return "MSU-MFSD + LCC-FASD (Combined Multi-Domain FAS Dataset)"
        return "MSU-MFSD (MSU Mobile Face Spoofing Database)"

    def get_benchmark_summary(self) -> Dict[str, Any]:
        """
        Loads verified ISO/IEC 30107-3 evaluation metrics and validation calibration
        figures from results/ artifacts if present on disk. Returns empty dicts if absent.
        """
        res_rel = self.config.get("paths", {}).get("results_dir", "results")
        res_dir = Path(res_rel) if Path(res_rel).is_absolute() else (self.project_root / res_rel)

        models_data: Dict[str, Dict[str, Any]] = {}
        cal_data: Dict[str, Any] = {}
        cal_path = res_dir / "threshold_calibration.json"
        if cal_path.exists():
            try:
                with open(cal_path, "r", encoding="utf-8") as f:
                    cal_data = json.load(f)
            except Exception:
                cal_data = {}

        # Optional CSV fallback for frame metrics
        csv_rows: Dict[str, Dict[str, str]] = {}
        comp_csv = res_dir / "model_comparison.csv"
        if comp_csv.exists():
            try:
                with open(comp_csv, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        m_name = str(row.get("Model", "")).lower()
                        key = "fusion" if "fusion" in m_name else ("baseline" if "baseline" in m_name else "")
                        if key:
                            csv_rows[key] = row
            except Exception:
                pass

        for m_type in ("baseline", "fusion"):
            entry: Dict[str, Any] = {}
            metrics_path = res_dir / f"metrics_{m_type}_test.json"
            if metrics_path.exists():
                try:
                    with open(metrics_path, "r", encoding="utf-8") as f:
                        bundle = json.load(f)
                    fm = bundle.get("frame_metrics", {})
                    vm = bundle.get("video_metrics", {})
                    entry.update({
                        "accuracy": float(fm.get("accuracy", 0.0)),
                        "precision": float(fm.get("precision", 0.0)),
                        "recall": float(fm.get("recall", 0.0)),
                        "f1_score": float(fm.get("f1_score", 0.0)),
                        "apcer": float(fm.get("apcer", 0.0)),
                        "bpcer": float(fm.get("bpcer", 0.0)),
                        "acer": float(fm.get("acer", 0.0)),
                        "auc": float(fm.get("auc", 0.0)),
                        "eer": float(fm.get("eer", 0.0)),
                        "total_samples": int(fm.get("total_samples", 0)),
                        "eval_threshold": float(bundle.get("threshold", 0.5)),
                        "video_accuracy": float(vm.get("accuracy", 0.0)) if vm else None,
                        "video_apcer": float(vm.get("apcer", 0.0)) if vm else None,
                        "video_acer": float(vm.get("acer", 0.0)) if vm else None,
                        "total_videos": int(vm.get("total_videos", 0)) if vm else 0,
                    })
                except Exception:
                    pass
            elif m_type in csv_rows:
                row = csv_rows[m_type]
                try:
                    entry.update({
                        "accuracy": float(row.get("Accuracy", 0.0)),
                        "precision": float(row.get("Precision", 0.0)),
                        "recall": float(row.get("Recall", 0.0)),
                        "f1_score": float(row.get("F1-Score", 0.0)),
                        "apcer": float(row.get("APCER", 0.0)),
                        "bpcer": float(row.get("BPCER", 0.0)),
                        "acer": float(row.get("ACER", 0.0)),
                        "auc": float(row.get("AUC", 0.0)),
                    })
                except Exception:
                    pass

            if m_type in cal_data:
                cal = cal_data[m_type]
                entry["val_eer"] = float(cal.get("eer", 0.0))
                entry["val_min_acer"] = float(cal.get("min_acer", 0.0))
                entry["val_auc"] = float(cal.get("auc", 0.0))
                entry["val_samples"] = int(cal.get("num_val_frames", 0))

            rw_path = res_dir / f"realworld_eval_{m_type}.json"
            if rw_path.exists():
                try:
                    with open(rw_path, "r", encoding="utf-8") as f:
                        rw = json.load(f)
                    entry["realworld_accuracy_pct"] = float(rw.get("overall_accuracy", 0.0))
                    entry["realworld_apcer_pct"] = float(rw.get("apcer_pct", 0.0))
                    entry["realworld_bpcer_pct"] = float(rw.get("bpcer_pct", 0.0))
                    entry["realworld_samples"] = int(rw.get("total_tested_samples", 0))
                except Exception:
                    pass

            if entry:
                models_data[m_type] = entry

        return {
            "dataset_summary": self._resolve_dataset_summary(),
            "models": models_data,
            "has_benchmark": any("accuracy" in v for v in models_data.values()),
        }

    def refresh_specs(self) -> Dict[str, ModelSpec]:
        """Scans and validates both supported architectures against local checkpoints."""
        inf_cfg = self.config.get("inference", {})
        img_sz = int(self.config.get("dataset", {}).get("image_size", 224))
        lbp_dim = int(self.config.get("model", {}).get("lbp_feature_dim", 944))
        dataset_summary = self._resolve_dataset_summary()

        definitions = [
            (
                "baseline",
                "ResNet34 Baseline",
                "ResNet34 (512-dim deep features -> MLP 256 -> 2)",
                f"RGB {img_sz}x{img_sz} (ImageNet normalized)",
            ),
            (
                "fusion",
                "ResNet34 + LBP Texture Fusion",
                f"ResNet34 (512-dim) + Uniform LBP 4x4 Grid ({lbp_dim}-dim) -> Concat 1456 -> MLP 256 -> 2",
                f"RGB {img_sz}x{img_sz} + Spatial Uniform LBP ({lbp_dim}-dim, L1/L2 norm)",
            ),
        ]

        specs: Dict[str, ModelSpec] = {}
        for m_type, disp_name, arch_desc, input_spec in definitions:
            ckpt_path = self._resolve_checkpoint_path(m_type)
            exists = ckpt_path.exists()
            valid, status_msg, meta = self._validate_checkpoint_file(m_type, ckpt_path)
            m_inf = inf_cfg.get(m_type, {})
            thresholds = {
                "threshold_nominal": float(inf_cfg.get("threshold", 0.50)),
                "threshold_live": float(m_inf.get("threshold_live", inf_cfg.get("threshold_live", 0.38))),
                "threshold_spoof": float(m_inf.get("threshold_spoof", inf_cfg.get("threshold_spoof", 0.55))),
            }
            specs[m_type] = ModelSpec(
                model_type=m_type,
                display_name=disp_name,
                architecture=arch_desc,
                dataset=dataset_summary,
                checkpoint_path=ckpt_path,
                input_spec=input_spec,
                num_classes=int(self.config.get("model", {}).get("num_classes", 2)),
                class_mapping=dict(CLASS_MAPPING),
                preprocessing_spec=(
                    f"BGR->RGB, Resize {img_sz}x{img_sz} (INTER_AREA), "
                    "Normalize mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]"
                ),
                thresholds=thresholds,
                checkpoint_exists=exists,
                checkpoint_valid=valid,
                status_message=status_msg,
                checkpoint_meta=meta,
            )

        self._specs_cache = specs
        return specs

    def get_specs(self) -> Dict[str, ModelSpec]:
        return dict(self._specs_cache)

    def get_valid_model_types(self) -> List[str]:
        return [k for k, spec in self._specs_cache.items() if spec.checkpoint_valid]

    def get_preferred_model_type(self, requested: str) -> Optional[str]:
        req = requested.lower()
        if req in self._specs_cache and self._specs_cache[req].checkpoint_valid:
            return req
        valid = self.get_valid_model_types()
        return valid[0] if valid else None

    def load_model(
        self,
        model_type: str,
        min_stable_frames: Optional[int] = None,
        temporal_window: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        Safely loads the requested model checkpoint into FaceAntiSpoofingPredictor.
        On failure, clears active predictor so inference cannot run on an invalid model.
        """
        self.refresh_specs()
        m_type = model_type.lower()
        if m_type not in self._specs_cache:
            self._predictor = None
            self._active_model_type = None
            self._load_error = f"Unknown model type: {model_type}"
            return False, self._load_error

        spec = self._specs_cache[m_type]
        if not spec.checkpoint_valid:
            self._predictor = None
            self._active_model_type = None
            self._load_error = f"Cannot load {spec.display_name}: {spec.status_message}"
            return False, self._load_error

        try:
            # Force pretrained=False during inference loading because all weights come from checkpoint
            load_cfg = dict(self.config)
            m_cfg = dict(self.config.get("model", {}))
            m_cfg["pretrained"] = False
            load_cfg["model"] = m_cfg

            device = str(get_device(load_cfg.get("project", {}).get("device", "cuda")))
            inf_cfg = load_cfg.get("inference", {})
            stable = max(2, int(min_stable_frames or inf_cfg.get("confirm_frames", 4)))
            window = max(stable, int(temporal_window or inf_cfg.get("smooth_window", 7)))

            predictor = FaceAntiSpoofingPredictor(
                checkpoint_path=str(spec.checkpoint_path),
                config=load_cfg,
                device=device,
                model_type=m_type,
                smooth_window=window,
                confirm_frames=stable,
                hysteresis_frames=int(inf_cfg.get("hysteresis_frames", 4)),
                enable_logging=False,
            )

            # Verify output shape and class mapping contract
            if getattr(predictor.model, "fusion_head", None) is not None:
                out_features = predictor.model.fusion_head[-1].out_features
            else:
                out_features = predictor.model.classifier[-1].out_features
            if out_features != 2:
                raise ValueError(f"Expected 2 output classes (0: LIVE, 1: SPOOF), got {out_features}")

            self._predictor = predictor
            self._active_model_type = m_type
            self._load_error = None
            return True, f"Loaded {spec.display_name} on {predictor.device}"
        except Exception as exc:
            self._predictor = None
            self._active_model_type = None
            self._load_error = f"Failed to load {spec.display_name}: {exc}"
            return False, self._load_error

    @property
    def predictor(self) -> Optional[FaceAntiSpoofingPredictor]:
        return self._predictor

    @property
    def active_model_type(self) -> Optional[str]:
        return self._active_model_type

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def get_active_spec(self) -> Optional[ModelSpec]:
        if self._active_model_type and self._active_model_type in self._specs_cache:
            return self._specs_cache[self._active_model_type]
        return None
