"""
실험 포인트 추적 및 정리 모듈
각 실험의 설정과 결과를 표 형식으로 정리합니다.
"""
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

class ExperimentTracker:
    def __init__(self, report_dir: Path):
        self.report_dir = Path(report_dir)
        self.experiments_file = self.report_dir / "experiments_summary.md"
        self.experiments_json = self.report_dir / "experiments_summary.json"
    
    def add_experiment(self, experiment_config: Dict[str, Any], metrics: Dict[str, float], report_number: int):
        """새 실험 포인트 추가"""
        experiment_entry = {
            "report_number": report_number,
            "timestamp": datetime.now().isoformat(),
            "config": experiment_config,
            "metrics": metrics
        }
        
        # 기존 실험 목록 로드
        experiments = self._load_experiments()
        experiments.append(experiment_entry)
        
        # 저장
        self._save_experiments(experiments)
        self._update_markdown_summary(experiments)
    
    def _load_experiments(self) -> List[Dict]:
        """기존 실험 목록 로드"""
        if self.experiments_json.exists():
            with open(self.experiments_json, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    
    def _save_experiments(self, experiments: List[Dict]):
        """실험 목록을 JSON으로 저장"""
        with open(self.experiments_json, "w", encoding="utf-8") as f:
            json.dump(experiments, f, indent=2, ensure_ascii=False)
    
    def _update_markdown_summary(self, experiments: List[Dict]):
        """마크다운 표 형식으로 정리"""
        with open(self.experiments_file, "w", encoding="utf-8") as f:
            f.write("# 실험 포인트 요약\n\n")
            f.write(f"**마지막 업데이트**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            if not experiments:
                f.write("아직 실험이 없습니다.\n")
                return
            
            # 실험 설정 요약 표
            f.write("## 실험 설정 요약\n\n")
            f.write("| # | 보고서 번호 | 매칭 방식 | 행동 맥락 | 분해 매칭 | 색상 가중치 | 형태 가중치 | 분해 가중치 |\n")
            f.write("|:-:|:----------:|:---------:|:---------:|:---------:|:----------:|:----------:|:----------:|\n")
            
            for i, exp in enumerate(experiments, 1):
                config = exp.get("config", {})
                matching_method = config.get("matching_method", "N/A")
                action_context = config.get("action_context", "N/A")
                use_decomposed = "✅" if config.get("use_decomposed", False) else "❌"
                color_weight = config.get("color_weight", "N/A")
                shape_weight = config.get("shape_weight", "N/A")
                decomposed_weight = config.get("decomposed_weight", "N/A")
                report_num = exp.get("report_number", "N/A")
                
                f.write(f"| {i} | {report_num} | {matching_method} | {action_context} | {use_decomposed} | {color_weight} | {shape_weight} | {decomposed_weight} |\n")
            
            f.write("\n---\n\n")
            
            # 실험 결과 요약 표
            f.write("## 실험 결과 요약\n\n")
            f.write("| # | 보고서 번호 | Object Selection<br>Accuracy | Target Grounding<br>Accuracy | Instruction<br>Success Rate | 총 샘플 |\n")
            f.write("|:-:|:----------:|:---------------------------:|:---------------------------:|:----------------------:|:-------:|\n")
            
            for i, exp in enumerate(experiments, 1):
                metrics = exp.get("metrics", {})
                report_num = exp.get("report_number", "N/A")
                obj_acc = metrics.get("object_selection_accuracy", 0)
                target_acc = metrics.get("target_grounding_accuracy", 0)
                success_rate = metrics.get("instruction_success_rate", 0)
                total = metrics.get("total_samples", 0)
                
                f.write(f"| {i} | {report_num} | {obj_acc:.2%} | {target_acc:.2%} | {success_rate:.2%} | {total} |\n")
            
            f.write("\n---\n\n")
            
            # 최고 성능 실험
            if experiments:
                best_exp = max(experiments, key=lambda x: x.get("metrics", {}).get("instruction_success_rate", 0))
                best_metrics = best_exp.get("metrics", {})
                f.write("## 🏆 최고 성능 실험\n\n")
                f.write(f"- **보고서 번호**: {best_exp.get('report_number', 'N/A')}\n")
                f.write(f"- **설정**: {best_exp.get('config', {})}\n")
                f.write(f"- **Instruction Success Rate**: {best_metrics.get('instruction_success_rate', 0):.2%}\n")
                f.write(f"- **Object Selection Accuracy**: {best_metrics.get('object_selection_accuracy', 0):.2%}\n")
                f.write(f"- **Target Grounding Accuracy**: {best_metrics.get('target_grounding_accuracy', 0):.2%}\n")
