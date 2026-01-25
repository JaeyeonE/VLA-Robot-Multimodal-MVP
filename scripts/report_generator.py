"""
보고서 생성 모듈
실험 결과를 텍스트, 그래프, HTML 형태로 생성합니다.
"""
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUI 없이 사용
import pandas as pd


class ReportGenerator:
    def __init__(self, output_dir: Path):
        self.base_output_dir = Path(output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 다음 번호 폴더 찾기
        self.report_number = self._get_next_report_number()
        self.output_dir = self.base_output_dir / str(self.report_number)
        self.output_dir.mkdir(exist_ok=True)
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def _get_next_report_number(self) -> int:
        """다음 보고서 번호를 찾습니다 (1, 2, 3...)"""
        existing_numbers = []
        for item in self.base_output_dir.iterdir():
            if item.is_dir() and item.name.isdigit():
                try:
                    existing_numbers.append(int(item.name))
                except ValueError:
                    continue
        
        if not existing_numbers:
            return 1
        
        return max(existing_numbers) + 1
        
    def generate_all_reports(self, results: List[Dict[str, Any]], detailed_results: List[Dict[str, Any]]):
        """모든 보고서 생성"""
        # 메트릭 계산
        metrics = self._calculate_metrics(results, detailed_results)
        
        # 텍스트 보고서 (마크다운)
        self._generate_markdown_report(metrics, detailed_results)
        
        # 그래프 생성
        self._generate_plots(metrics, detailed_results)
        
        # HTML 보고서
        self._generate_html_report(metrics, detailed_results)
        
        # CSV 저장
        self._save_csv(detailed_results)
        
        # JSON 결과 저장
        self._save_json_results(results, detailed_results, metrics)
        
        print(f"\n[보고서 생성 완료] {self.output_dir}")
        print(f"  - 텍스트 보고서: report.md")
        print(f"  - HTML 보고서: report.html")
        print(f"  - 그래프: plots/")
        print(f"  - CSV 결과: results.csv")
        print(f"  - JSON 결과: results.json")
    
    def _calculate_metrics(self, results: List[Dict], detailed_results: List[Dict]) -> Dict[str, float]:
        """평가 메트릭 계산"""
        total = len(detailed_results)
        if total == 0:
            return {}
        
        # Object Selection Accuracy (detailed_results에서 계산)
        object_correct = sum(1 for dr in detailed_results if dr.get("pred_object") == dr.get("gt_object"))
        object_selection_accuracy = object_correct / total
        
        # Target Grounding Accuracy (detailed_results에서 계산)
        target_correct = sum(1 for dr in detailed_results if dr.get("pred_target") == dr.get("gt_target"))
        target_grounding_accuracy = target_correct / total
        
        # Instruction Success Rate (both correct)
        instruction_success_rate = sum(1 for r in results if r.get("success", False)) / total
        
        return {
            "object_selection_accuracy": object_selection_accuracy,
            "target_grounding_accuracy": target_grounding_accuracy,
            "instruction_success_rate": instruction_success_rate,
            "total_samples": total,
            "object_correct": object_correct,
            "target_correct": target_correct,
            "both_correct": int(instruction_success_rate * total)
        }
    
    def _generate_markdown_report(self, metrics: Dict[str, float], detailed_results: List[Dict]):
        """마크다운 텍스트 보고서 생성"""
        report_path = self.output_dir / "report.md"
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Vision–Language Grounding MVP for VLA-Robot Systems Experiment Report\n\n")
            f.write(f"**생성 시간**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            # 요약 메트릭
            f.write("## 📊 평가 메트릭 요약\n\n")
            f.write("| 메트릭 | 값 |\n")
            f.write("|--------|-----|\n")
            f.write(f"| Object Selection Accuracy | {metrics['object_selection_accuracy']:.2%} ({metrics['object_correct']}/{metrics['total_samples']}) |\n")
            f.write(f"| Target Grounding Accuracy | {metrics['target_grounding_accuracy']:.2%} ({metrics['target_correct']}/{metrics['total_samples']}) |\n")
            f.write(f"| Instruction Success Rate | {metrics['instruction_success_rate']:.2%} ({metrics['both_correct']}/{metrics['total_samples']}) |\n")
            f.write(f"| 총 샘플 수 | {metrics['total_samples']} |\n\n")
            
            # 상세 결과
            f.write("## 📋 상세 결과\n\n")
            f.write("| Scene ID | Instruction | GT Object | Pred Object | GT Target | Pred Target | Success |\n")
            f.write("|----------|-------------|-----------|-------------|-----------|-------------|---------|\n")
            
            for result in detailed_results:
                scene_id = result.get("scene_id", "N/A")
                instruction = result.get("instruction", "N/A")
                gt_object = result.get("gt_object", "N/A")
                pred_object = result.get("pred_object", "N/A")
                gt_target = result.get("gt_target", "N/A")
                pred_target = result.get("pred_target", "N/A")
                success = "✅" if result.get("success", False) else "❌"
                
                f.write(f"| {scene_id} | {instruction[:30]}... | {gt_object} | {pred_object} | {gt_target} | {pred_target} | {success} |\n")
            
            f.write("\n---\n\n")
            
            # 오류 분석
            f.write("## 🔍 오류 분석\n\n")
            failed_cases = [r for r in detailed_results if not r.get("success", False)]
            f.write(f"총 {len(failed_cases)}개의 실패 케이스가 있습니다.\n\n")
            
            for i, case in enumerate(failed_cases[:10], 1):  # 최대 10개만 표시
                f.write(f"### 실패 케이스 {i}: {case.get('scene_id', 'N/A')}\n\n")
                f.write(f"- **Instruction**: {case.get('instruction', 'N/A')}\n")
                f.write(f"- **GT Object**: {case.get('gt_object', 'N/A')} → **Pred Object**: {case.get('pred_object', 'N/A')}\n")
                f.write(f"- **GT Target**: {case.get('gt_target', 'N/A')} → **Pred Target**: {case.get('pred_target', 'N/A')}\n\n")
    
    def _generate_plots(self, metrics: Dict[str, float], detailed_results: List[Dict]):
        """그래프 생성"""
        plots_dir = self.output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # 1. 메트릭 바 차트
        fig, ax = plt.subplots(figsize=(10, 6))
        metric_names = ["Object Selection\nAccuracy", "Target Grounding\nAccuracy", "Instruction\nSuccess Rate"]
        metric_values = [
            metrics['object_selection_accuracy'],
            metrics['target_grounding_accuracy'],
            metrics['instruction_success_rate']
        ]
        
        bars = ax.bar(metric_names, metric_values, color=['#4CAF50', '#2196F3', '#FF9800'])
        ax.set_ylim(0, 1)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Vision–Language Grounding MVP for VLA-Robot Systems Evaluation Metrics', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # 값 표시
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2%}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(plots_dir / "metrics_bar.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Success / Failure distribution pie chart
        fig, ax = plt.subplots(figsize=(8, 8))
        success_count = metrics['both_correct']
        fail_count = metrics['total_samples'] - success_count
        
        labels = ['Success', 'Failure']
        sizes = [success_count, fail_count]
        colors = ['#4CAF50', '#F44336']
        explode = (0.05, 0)
        
        ax.pie(sizes, explode=explode, labels=labels, colors=colors,
               autopct='%1.1f%%', shadow=True, startangle=90,
               textprops={'fontsize': 12, 'fontweight': 'bold'})
        ax.set_title('Instruction Success Rate Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(plots_dir / "success_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Scene-wise success (if any)
        if len(detailed_results) > 0:
            scene_ids = [r.get("scene_id", f"Scene {i}") for i, r in enumerate(detailed_results)]
            successes = [1 if r.get("success", False) else 0 for r in detailed_results]
            
            fig, ax = plt.subplots(figsize=(14, 6))
            colors_bar = ['#4CAF50' if s else '#F44336' for s in successes]
            ax.bar(range(len(scene_ids)), successes, color=colors_bar)
            ax.set_xlabel('Scene', fontsize=11)
            ax.set_ylabel('Success (1) / Failure (0)', fontsize=11)
            ax.set_title('Success/Failure Distribution by Scene', fontsize=14, fontweight='bold')
            ax.set_xticks(range(len(scene_ids)))
            ax.set_xticklabels(scene_ids, rotation=45, ha='right')
            ax.set_ylim(-0.1, 1.1)
            ax.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(plots_dir / "scene_wise_results.png", dpi=300, bbox_inches='tight')
            plt.close()
    
    def _generate_html_report(self, metrics: Dict[str, float], detailed_results: List[Dict]):
        """HTML 보고서 생성"""
        html_path = self.output_dir / "report.html"
        
        # 그래프 이미지 경로
        plots_dir = "plots"
        
        html_content = f"""
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vision–Language Grounding MVP for VLA-Robot Systems Experiment Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
            border-left: 4px solid #2196F3;
            padding-left: 15px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .metric-card h3 {{
            margin: 0 0 10px 0;
            font-size: 14px;
            opacity: 0.9;
        }}
        .metric-card .value {{
            font-size: 36px;
            font-weight: bold;
            margin: 10px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .success {{
            color: #4CAF50;
            font-weight: bold;
        }}
        .failure {{
            color: #F44336;
            font-weight: bold;
        }}
        .plot-container {{
            text-align: center;
            margin: 30px 0;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Vision–Language Grounding MVP for VLA-Robot Systems Experiment Report</h1>
        <p><strong>생성 시간</strong>: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>📊 평가 메트릭 요약</h2>
        <div class="metrics-grid">
            <div class="metric-card">
                <h3>Object Selection Accuracy</h3>
                <div class="value">{metrics['object_selection_accuracy']:.2%}</div>
                <p>{metrics['object_correct']}/{metrics['total_samples']} correct</p>
            </div>
            <div class="metric-card">
                <h3>Target Grounding Accuracy</h3>
                <div class="value">{metrics['target_grounding_accuracy']:.2%}</div>
                <p>{metrics['target_correct']}/{metrics['total_samples']} correct</p>
            </div>
            <div class="metric-card">
                <h3>Instruction Success Rate</h3>
                <div class="value">{metrics['instruction_success_rate']:.2%}</div>
                <p>{metrics['both_correct']}/{metrics['total_samples']} correct</p>
            </div>
        </div>
        
        <h2>📈 시각화</h2>
        <div class="plot-container">
            <h3>평가 메트릭 비교</h3>
            <img src="{plots_dir}/metrics_bar.png" alt="Metrics Bar Chart">
        </div>
        <div class="plot-container">
            <h3>성공/실패 분포</h3>
            <img src="{plots_dir}/success_distribution.png" alt="Success Distribution">
        </div>
        <div class="plot-container">
            <h3>Scene별 결과</h3>
            <img src="{plots_dir}/scene_wise_results.png" alt="Scene-wise Results">
        </div>
        
        <h2>📋 상세 결과</h2>
        <table>
            <thead>
                <tr>
                    <th>Scene ID</th>
                    <th>Instruction</th>
                    <th>GT Object</th>
                    <th>Pred Object</th>
                    <th>GT Target</th>
                    <th>Pred Target</th>
                    <th>Success</th>
                </tr>
            </thead>
            <tbody>
"""
        
        for result in detailed_results:
            scene_id = result.get("scene_id", "N/A")
            instruction = result.get("instruction", "N/A")
            gt_object = result.get("gt_object", "N/A")
            pred_object = result.get("pred_object", "N/A")
            gt_target = result.get("gt_target", "N/A")
            pred_target = result.get("pred_target", "N/A")
            success = result.get("success", False)
            success_class = "success" if success else "failure"
            success_text = "✅ 성공" if success else "❌ 실패"
            
            html_content += f"""
                <tr>
                    <td>{scene_id}</td>
                    <td>{instruction[:50]}...</td>
                    <td>{gt_object}</td>
                    <td class="{success_class if pred_object == gt_object else 'failure'}">{pred_object}</td>
                    <td>{gt_target}</td>
                    <td class="{success_class if pred_target == gt_target else 'failure'}">{pred_target}</td>
                    <td class="{success_class}">{success_text}</td>
                </tr>
"""
        
        html_content += """
            </tbody>
        </table>
    </div>
</body>
</html>
"""
        
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
    
    def _save_csv(self, detailed_results: List[Dict]):
        """CSV로 결과 저장"""
        csv_path = self.output_dir / "results.csv"
        df = pd.DataFrame(detailed_results)
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    def _save_json_results(self, results: List[Dict], detailed_results: List[Dict], metrics: Dict):
        """JSON으로 결과 저장"""
        json_path = self.output_dir / "results.json"
        output = {
            "report_number": self.report_number,
            "timestamp": self.timestamp,
            "created_at": datetime.now().isoformat(),
            "metrics": metrics,
            "summary": {
                "total_samples": len(results),
                "object_selection_accuracy": metrics['object_selection_accuracy'],
                "target_grounding_accuracy": metrics['target_grounding_accuracy'],
                "instruction_success_rate": metrics['instruction_success_rate']
            },
            "detailed_results": detailed_results
        }
        
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
