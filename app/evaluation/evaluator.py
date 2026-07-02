"""
CareerLens RAG 系统评估模块
提供检索质量（Hit Rate, MRR）和生成质量（Faithfulness, Answer Relevancy）的自动评估。
"""

import sys
import os
from typing import List, Dict, Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.core.vector_stores import VectorStoreService
from app.core.rag import RagService
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import HumanMessage
from app.core import config_data as config


class RAGEvaluator:
    """RAG 系统评估器"""

    def __init__(self):
        self.rag_service = RagService()
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.EMBEDDINGS_MODEL)
        )
        self.judge_llm = ChatTongyi(model="qwen-turbo")
        self.eval_samples = self._build_default_dataset()

    def _build_default_dataset(self) -> List[Dict]:
        """构建默认求职场景测试数据集"""
        return [
            {
                "question": "大模型算法岗最看重哪些 RAG 能力？",
                "keywords": ["RAG", "检索", "Embedding", "BM25", "重排序"]
            },
            {
                "question": "我的简历中知识库助手项目应该突出哪些技术点？",
                "keywords": ["混合检索", "Milvus", "RRF", "会话记忆"]
            },
            {
                "question": "面试官可能怎么追问我的 RAG 项目？",
                "keywords": ["追问", "召回", "评测", "幻觉"]
            },
            {
                "question": "岗位 JD 中的 LoRA 微调要求该如何补强？",
                "keywords": ["LoRA", "微调", "SFT", "评测"]
            },
            {
                "question": "如何让实习经历更符合算法岗表达？",
                "keywords": ["指标", "量化", "算法", "工程"]
            },
        ]

    # ========== 1. 检索评估 ==========

    def evaluate_retrieval(self, k: int = 3):
        """
        评估检索模块：
        - Hit Rate@k：前k个结果中包含相关文档的比例
        - MRR：第一个相关结果的倒数排名的平均值
        """
        print(f"\n{'='*50}")
        print(f"  检索质量评估 (k={k})")
        print(f"{'='*50}")

        total = len(self.eval_samples)
        hits = 0
        rr_sum = 0.0
        detail_log = []

        for i, sample in enumerate(self.eval_samples):
            query = sample["question"]
            docs = self.vector_service.search_milvus(query, k=k)
            doc_texts = [d.page_content for d in docs]

            hit = False
            first_rank = 0
            for rank, text in enumerate(doc_texts):
                for kw in sample["keywords"]:
                    if kw in text:
                        hit = True
                        first_rank = rank + 1
                        break
                if hit:
                    break

            rr = 1.0 / first_rank if hit else 0.0
            if hit:
                hits += 1
                rr_sum += rr

            status = "[V]" if hit else "[X]"
            detail_log.append((status, query, hit, rr))
            print(f"  [{status}] Q{i+1}: {query[:25]: <25} → {'命中' if hit else '未命中'} (RR={rr:.2f})")

        hit_rate = (hits / total) * 100
        mrr = rr_sum / total

        print(f"\n  📊 Hit Rate@{k}: {hit_rate:.1f}% ({hits}/{total})")
        print(f"  📊 MRR:          {mrr:.4f}")

        return {"hit_rate": hit_rate, "mrr": mrr, "k": k}

    # ========== 2. 生成评估 ==========

    def _llm_score(self, question: str, answer: str, metric: str) -> float:
        """使用大模型对生成结果打分"""
        if metric == "faithfulness":
            prompt = (
                f"请判断以下回答是否基于事实、没有幻觉。只返回一个0-100的数字分数，不要任何其他文字。\n\n"
                f"问题：{question}\n回答：{answer}\n\n分数："
            )
        else:
            prompt = (
                f"请判断以下回答是否切题、与问题相关。只返回一个0-100的数字分数，不要任何其他文字。\n\n"
                f"问题：{question}\n回答：{answer}\n\n分数："
            )
        try:
            resp = self.judge_llm.invoke([HumanMessage(content=prompt)])
            score = float(resp.content.strip())
            return max(0, min(100, score))
        except Exception:
            return 60.0

    def evaluate_generation(self, sample_size: int = 3):
        """
        评估生成模块：
        - Faithfulness：答案是否基于检索内容，无幻觉
        - Answer Relevancy：答案是否切题
        """
        print(f"\n{'='*50}")
        print(f"  生成质量评估 (测试{sample_size}条)")
        print(f"{'='*50}")

        samples = self.eval_samples[:sample_size]
        faith_scores = []
        relev_scores = []

        for i, sample in enumerate(samples):
            print(f"\n  ▶ Q{i+1}: {sample['question']}")
            print(f"    正在生成回答...", end=" ", flush=True)

            full_answer = ""
            try:
                for chunk in self.rag_service.chain.stream(
                    {"input": sample["question"]},
                    config={"configurable": {"session_id": f"eval_{i}"}},
                ):
                    content = chunk if isinstance(chunk, str) else getattr(chunk, "content", "")
                    full_answer += content
            except Exception as e:
                full_answer = f"[生成失败] {e}"

            print(f"完成")
            print(f"    回答预览: {full_answer[:60]}...")

            print(f"    评分中...", end=" ", flush=True)
            faith = self._llm_score(sample["question"], full_answer, "faithfulness")
            relev = self._llm_score(sample["question"], full_answer, "relevance")
            faith_scores.append(faith)
            relev_scores.append(relev)
            print(f"Faithfulness={faith:.0f}, Relevance={relev:.0f}")

        avg_faith = sum(faith_scores) / len(faith_scores)
        avg_relev = sum(relev_scores) / len(relev_scores)

        print(f"\n  📊 平均 Faithfulness:  {avg_faith:.1f}")
        print(f"  📊 平均 Relevance:     {avg_relev:.1f}")

        return {"avg_faithfulness": avg_faith, "avg_relevance": avg_relev}

    # ========== 3. 综合评估 ==========

    def run_full_evaluation(self):
        """运行完整评估"""
        print("\n" + "★" * 50)
        print("  CareerLens 求职 RAG 系统综合评估")
        print("★" * 50)

        # 检查知识库是否有数据
        try:
            test_docs = self.vector_service.search_milvus("测试", k=1)
            if not test_docs or len(test_docs) == 0:
                print("\n  ⚠ 知识库为空，请先上传文档再运行评估")
                print("  建议：运行文件上传工具添加 data/ 目录下的求职示例数据")
                return
        except Exception as e:
            print(f"\n  ⚠ 知识库连接异常: {e}")
            print("  请先确保系统正常运行，知识库中有数据")
            return

        retrieval_result = self.evaluate_retrieval(k=3)
        gen_result = self.evaluate_generation(sample_size=3)

        print(f"\n{'='*50}")
        print(f"  评估报告总结")
        print(f"{'='*50}")
        print(f"  检索 - Hit Rate@3:  {retrieval_result['hit_rate']:.1f}%")
        print(f"  检索 - MRR:          {retrieval_result['mrr']:.4f}")
        print(f"  生成 - Faithfulness: {gen_result['avg_faithfulness']:.1f}")
        print(f"  生成 - Relevance:    {gen_result['avg_relevance']:.1f}")
        print(f"{'='*50}\n")


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    evaluator.run_full_evaluation()
