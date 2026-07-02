"""
RAG 系统评估入口脚本
从项目根目录运行即可测试检索和生成质量。

用法：
    python run_evaluation.py             # 运行完整评估
    python run_evaluation.py --retrieval # 仅评估检索
    python run_evaluation.py --gen       # 仅评估生成
"""

import sys
import argparse

from app.evaluation.evaluator import RAGEvaluator


def main():
    parser = argparse.ArgumentParser(description="RAG 系统评估工具")
    parser.add_argument("--retrieval", action="store_true", help="仅评估检索质量")
    parser.add_argument("--gen", action="store_true", help="仅评估生成质量")
    args = parser.parse_args()

    evaluator = RAGEvaluator()

    if args.retrieval:
        evaluator.evaluate_retrieval(k=3)
    elif args.gen:
        evaluator.evaluate_generation(sample_size=3)
    else:
        evaluator.run_full_evaluation()


if __name__ == "__main__":
    main()
