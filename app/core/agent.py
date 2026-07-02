"""Agent orchestration layer for CareerLens.

The upgraded implementation uses an LLM-first plan-and-execute workflow:

1. LLM Planner emits a structured task plan and candidate tools.
2. Tool routing is performed from the planner output and can fall back to
   deterministic routing when the model or API key is unavailable.
3. A compact ReAct loop records Thought -> Action -> Observation steps.
4. Long-term memory is stored as a structured candidate profile instead of
   plain append-only text.

All LLM calls are optional. The service remains demo-friendly and can still run
with local fallback logic if DASHSCOPE_API_KEY is not configured.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterable

from app.core import config_data as config
from app.core.logger import logger


ALLOWED_TOOLS = {
    "memory_lookup",
    "hybrid_retrieval",
    "job_match",
    "resume_diagnosis",
    "interview_coach",
    "gap_analysis",
}


@dataclass
class AgentToolResult:
    name: str
    title: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ReActStep:
    thought: str
    action: str
    observation: str


@dataclass
class AgentPlan:
    mode: str
    objective: str
    plan: list[str]
    tools: list[str]
    answer_style: str
    planner_source: str = "fallback"


@dataclass
class AgentRun:
    mode: str
    objective: str
    plan: list[str]
    selected_tools: list[str]
    tool_results: list[AgentToolResult]
    react_steps: list[ReActStep]
    reflection: str
    memory_updates: list[str]
    planner_source: str = "fallback"
    answer_style: str = "结论-证据-建议-下一步"

    def status_lines(self) -> Iterable[str]:
        yield "[状态] Agent 正在调用 LLM Planner 生成结构化计划...\n"
        yield f"[Planner] 来源：{self.planner_source}；工作模式：{self.mode}\n"
        yield f"[Planner] 目标：{self.objective}\n"
        for index, step in enumerate(self.plan, 1):
            yield f"[Agent计划] {index}. {step}\n"
        yield "[状态] Agent 正在根据计划动态选择工具...\n"
        for name in self.selected_tools:
            yield f"[ToolRouting] 选择工具：{name}\n"
        yield "[状态] Agent 正在执行 ReAct 工具循环...\n"
        for step in self.react_steps:
            yield f"[Thought] {step.thought}\n"
            yield f"[Action] {step.action}\n"
            yield f"[Observation] {step.observation}\n"
        yield "[状态] Agent 正在执行答案反思检查...\n"
        yield f"[Reflection] {self.reflection}\n"
        for item in self.memory_updates:
            yield f"[Memory] {item}\n"


class StructuredMemory:
    """Structured long-term memory for candidate profile and task history."""

    DEFAULT_PROFILE = {
        "candidate_profile": {
            "target_roles": [],
            "skills": [],
            "projects": [],
            "weaknesses": [],
            "preferences": [],
        },
        "interaction_history": [],
        "updated_at": "",
    }

    def __init__(self, path: str | None = None) -> None:
        self.path = path or getattr(config, "AGENT_MEMORY_PROFILE_PATH", config.AGENT_MEMORY_PATH)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def load_profile(self) -> dict:
        if not os.path.exists(self.path):
            return json.loads(json.dumps(self.DEFAULT_PROFILE, ensure_ascii=False))
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            profile = json.loads(json.dumps(self.DEFAULT_PROFILE, ensure_ascii=False))
            profile.update(data)
            profile["candidate_profile"].update(data.get("candidate_profile", {}))
            return profile
        except (json.JSONDecodeError, OSError) as exc:
            logger.error(f"[Memory] 读取结构化记忆失败: {exc}")
            return json.loads(json.dumps(self.DEFAULT_PROFILE, ensure_ascii=False))

    def load_recent(self, limit: int = 6) -> list[dict]:
        data = self.load_profile()
        history = data.get("interaction_history", [])[-limit:]
        profile = data.get("candidate_profile", {})
        summary = []
        for key, label in (
            ("target_roles", "目标岗位"),
            ("skills", "技能标签"),
            ("projects", "项目标签"),
            ("weaknesses", "待补强项"),
            ("preferences", "表达偏好"),
        ):
            values = profile.get(key, [])
            if values:
                summary.append({"type": key, "content": f"{label}：" + "、".join(values[:8])})
        return summary + history

    def update(self, query: str, answer: str, mode: str, run: AgentRun | None = None) -> list[str]:
        data = self.load_profile()
        profile = data["candidate_profile"]
        text = f"{query}\n{answer}"
        updates: list[str] = []

        def add_unique(bucket: str, value: str) -> None:
            if value and value not in profile[bucket]:
                profile[bucket].append(value)
                updates.append(f"{self._bucket_label(bucket)}：{value}")

        if any(word in text for word in ("大模型算法", "算法岗", "AI应用", "RAG")):
            add_unique("target_roles", "大模型算法岗/AI应用算法岗")
        for skill in ("RAG", "Agent", "Milvus", "BM25", "RRF", "Embedding", "Prompt", "LoRA", "评估", "微调"):
            if skill.lower() in text.lower():
                add_unique("skills", skill)
        if any(word in text for word in ("知识库", "求职助手", "CareerLens", "混合检索")):
            add_unique("projects", "CareerLens Agentic RAG 求职助手")
        if any(word in text for word in ("不足", "短板", "补强", "缺少", "需要提升")):
            add_unique("weaknesses", f"{mode} 场景需要继续补强证据和量化表达")
        if any(word in text for word in ("简历", "量化", "表达")):
            add_unique("preferences", "简历建议优先输出可直接替换的量化表达")
        if any(word in text for word in ("面试", "追问", "答辩")):
            add_unique("preferences", "面试追问需要同时给出答题结构")

        data["interaction_history"].append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "query": query[:180],
            "tools": run.selected_tools if run else [],
            "reflection": run.reflection if run else "",
        })
        data["interaction_history"] = data["interaction_history"][-30:]
        data["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        if not updates:
            updates.append("结构化记忆已检查，本轮未发现新的稳定画像字段")
        return updates[:6]

    def _bucket_label(self, bucket: str) -> str:
        return {
            "target_roles": "目标岗位",
            "skills": "技能标签",
            "projects": "项目标签",
            "weaknesses": "待补强项",
            "preferences": "偏好",
        }.get(bucket, bucket)


LongTermMemory = StructuredMemory


class CareerAgentService:
    """LLM-first Agent coordinator around the existing RagService."""

    def __init__(self, rag_service) -> None:
        self.rag_service = rag_service
        self.memory = StructuredMemory()
        self.planner_llm = self._build_llm("qwen-turbo")
        self.reflect_llm = self._build_llm("qwen-turbo")
        self.tools: dict[str, Callable[[str, list[dict]], AgentToolResult]] = {
            "memory_lookup": self._tool_memory_lookup,
            "hybrid_retrieval": self._tool_hybrid_retrieval,
            "resume_diagnosis": self._tool_resume_diagnosis,
            "interview_coach": self._tool_interview_coach,
            "job_match": self._tool_job_match,
            "gap_analysis": self._tool_gap_analysis,
        }

    def prepare(self, query: str) -> AgentRun:
        memory_items = self.memory.load_recent()
        plan = self._llm_plan(query, memory_items)
        selected_tools = self._route_tools(plan, query)
        tool_results: list[AgentToolResult] = []
        react_steps: list[ReActStep] = []

        for name in selected_tools:
            thought = self._thought_for_tool(name, plan)
            try:
                result = self.tools[name](query, memory_items)
            except Exception as exc:
                logger.error(f"[Agent] 工具 {name} 调用失败: {exc}")
                result = AgentToolResult(
                    name=name,
                    title=f"{name} 调用失败",
                    content=f"工具执行失败：{exc}",
                    metadata={"error": True},
                )
            tool_results.append(result)
            observation = self._summarize_observation(result)
            react_steps.append(ReActStep(thought=thought, action=name, observation=observation))

        reflection = self._reflect(query, plan, tool_results)
        return AgentRun(
            mode=plan.mode,
            objective=plan.objective,
            plan=plan.plan,
            selected_tools=selected_tools,
            tool_results=tool_results,
            react_steps=react_steps,
            reflection=reflection,
            memory_updates=[],
            planner_source=plan.planner_source,
            answer_style=plan.answer_style,
        )

    def compose_agent_context(self, run: AgentRun) -> str:
        sections = [
            "你正在以 CareerLens Agent 的身份工作。",
            f"工作模式：{run.mode}",
            f"本轮目标：{run.objective}",
            f"回答风格：{run.answer_style}",
            "",
            "LLM Planner 输出的任务计划：",
            *[f"- {step}" for step in run.plan],
            "",
            "ReAct 执行轨迹：",
        ]
        for step in run.react_steps:
            sections.append(f"Thought: {step.thought}\nAction: {step.action}\nObservation: {step.observation}")
        sections.append("")
        sections.append("工具调用结果：")
        for result in run.tool_results:
            sections.append(f"### {result.title}\n{result.content}")
        sections.extend([
            "",
            f"反思结论：{run.reflection}",
            "请严格基于以上工具证据和知识库资料回答用户。不要编造用户未提供的经历、指标、公司要求。",
        ])
        return "\n".join(sections)

    def finalize(self, query: str, answer: str, run: AgentRun) -> list[str]:
        updates = self.memory.update(query, answer, run.mode, run)
        run.memory_updates = updates
        return updates

    def _build_llm(self, model: str):
        if not config.DASHSCOPE_API_KEY:
            return None
        try:
            from langchain_community.chat_models.tongyi import ChatTongyi

            return ChatTongyi(model=model)
        except Exception as exc:
            logger.error(f"[Agent] 初始化 LLM 失败: {exc}")
            return None

    def _llm_plan(self, query: str, memory_items: list[dict]) -> AgentPlan:
        if self.planner_llm is None:
            return self._fallback_plan(query)

        prompt = f"""
你是 CareerLens 的 Agent Planner。请为求职 RAG 系统生成严格 JSON，不要输出 Markdown。
可用工具：{", ".join(sorted(ALLOWED_TOOLS))}

工具说明：
- memory_lookup: 读取候选人的结构化长期记忆
- hybrid_retrieval: 使用 Milvus + BM25 + RRF 检索 JD、简历、项目、面试题库
- job_match: 做岗位要求和候选人证据匹配
- resume_diagnosis: 诊断简历表达、量化结果和项目贡献
- interview_coach: 生成模拟面试追问和答题结构
- gap_analysis: 总结能力差距和补强路线

长期记忆摘要：
{json.dumps(memory_items, ensure_ascii=False)}

用户问题：
{query}

输出 JSON 字段：
mode: 岗位匹配/简历诊断/模拟面试/综合求职分析
objective: 一句话任务目标
plan: 3-6 个执行步骤数组
tools: 按执行顺序选择 2-5 个工具，必须来自可用工具
answer_style: 最终回答结构
"""
        try:
            from langchain_core.messages import HumanMessage

            resp = self.planner_llm.invoke([HumanMessage(content=prompt)])
            data = self._parse_json(getattr(resp, "content", str(resp)))
            return self._normalize_plan(data, "llm")
        except Exception as exc:
            logger.error(f"[Agent] LLM Planner 失败，使用兜底计划: {exc}")
            return self._fallback_plan(query)

    def _normalize_plan(self, data: dict, source: str) -> AgentPlan:
        fallback = self._fallback_plan("")
        tools = [tool for tool in data.get("tools", []) if tool in ALLOWED_TOOLS]
        if "memory_lookup" not in tools:
            tools.insert(0, "memory_lookup")
        if "hybrid_retrieval" not in tools:
            tools.insert(1, "hybrid_retrieval")
        return AgentPlan(
            mode=data.get("mode") or fallback.mode,
            objective=data.get("objective") or fallback.objective,
            plan=[str(item) for item in data.get("plan", [])][:6] or fallback.plan,
            tools=tools[:5],
            answer_style=data.get("answer_style") or fallback.answer_style,
            planner_source=source,
        )

    def _parse_json(self, text: str) -> dict:
        text = text.strip()
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            text = match.group(0)
        return json.loads(text)

    def _fallback_plan(self, query: str) -> AgentPlan:
        mode = self._detect_mode(query)
        plan = [
            "读取结构化长期记忆，确认候选人画像和历史短板",
            "基于问题生成检索意图并调用混合检索获取证据",
            "根据任务类型选择岗位匹配、简历诊断或模拟面试工具",
            "检查工具结果是否有证据支撑，必要时提示用户补充资料",
            "沉淀新的技能标签、项目标签和待补强项到结构化记忆",
        ]
        tools = ["memory_lookup", "hybrid_retrieval"]
        if mode == "岗位匹配":
            tools.extend(["job_match", "gap_analysis"])
        elif mode == "简历诊断":
            tools.extend(["resume_diagnosis", "gap_analysis"])
        elif mode == "模拟面试":
            tools.extend(["interview_coach", "gap_analysis"])
        else:
            tools.extend(["job_match", "resume_diagnosis", "gap_analysis"])
        return AgentPlan(
            mode=mode,
            objective="结合求职知识库、长期记忆和任务工具生成可执行建议",
            plan=plan,
            tools=tools,
            answer_style="结论 - 证据 - 风险缺口 - 下一步行动",
            planner_source="fallback",
        )

    def _route_tools(self, plan: AgentPlan, query: str) -> list[str]:
        routed: list[str] = []
        for tool in plan.tools:
            if tool in self.tools and tool not in routed:
                routed.append(tool)
        if not routed:
            routed = self._fallback_plan(query).tools
        return routed[:5]

    def _thought_for_tool(self, tool_name: str, plan: AgentPlan) -> str:
        return {
            "memory_lookup": "先读取结构化记忆，避免重复询问候选人已沉淀的信息。",
            "hybrid_retrieval": "需要从 JD、简历、项目和题库中召回证据，降低幻觉。",
            "job_match": "需要把岗位要求映射到候选人的项目证据和能力缺口。",
            "resume_diagnosis": "需要检查简历表达是否有量化指标、个人贡献和技术深度。",
            "interview_coach": "需要把项目材料转成递进追问和答题结构。",
            "gap_analysis": "需要将工具观察汇总为可执行补强路线。",
        }.get(tool_name, f"根据 {plan.mode} 目标调用 {tool_name}。")

    def _summarize_observation(self, result: AgentToolResult) -> str:
        if result.metadata.get("error"):
            return "工具失败，最终回答需要说明不确定性。"
        text = re.sub(r"\s+", " ", result.content).strip()
        if result.name == "hybrid_retrieval":
            return f"召回 {result.metadata.get('doc_count', 0)} 条证据；{text[:160]}"
        return text[:180] if text else "工具未返回有效内容。"

    def _detect_mode(self, query: str) -> str:
        lower = query.lower()
        if any(k in query for k in ("面试", "追问", "答辩", "hr")):
            return "模拟面试"
        if any(k in query for k in ("JD", "岗位", "职位", "匹配", "要求")) or "job" in lower:
            return "岗位匹配"
        if any(k in query for k in ("简历", "表达", "项目经历", "经历")):
            return "简历诊断"
        return "综合求职分析"

    def _tool_memory_lookup(self, query: str, memory_items: list[dict]) -> AgentToolResult:
        if not memory_items:
            content = "暂无结构化长期记忆，本轮将从用户输入和知识库证据建立候选人画像。"
        else:
            content = "\n".join(f"- {item.get('content') or item}" for item in memory_items)
        return AgentToolResult("memory_lookup", "结构化长期记忆检索", content)

    def _tool_hybrid_retrieval(self, query: str, memory_items: list[dict]) -> AgentToolResult:
        status, docs = self.rag_service.vector_service.hybrid_search_workflow(query)
        snippets = []
        for index, doc in enumerate(docs, 1):
            source = doc.metadata.get("filename", "未知来源")
            text = re.sub(r"\s+", " ", doc.page_content).strip()
            snippets.append(f"{index}. 来源：{source}\n   证据：{text[:280]}")
        content = "\n".join(snippets) if snippets else "未召回到明确证据，回答时需要提示用户补充 JD、简历或项目资料。"
        return AgentToolResult(
            "hybrid_retrieval",
            "混合检索工具 Milvus+BM25+RRF",
            content,
            {"status": status, "doc_count": len(docs)},
        )

    def _tool_job_match(self, query: str, memory_items: list[dict]) -> AgentToolResult:
        keywords = self._keyword_hits(query, ["RAG", "Agent", "微调", "评估", "部署", "向量检索", "Prompt", "LoRA"])
        focus = "、".join(keywords) if keywords else "大模型基础、RAG 工程、评估闭环、服务部署"
        content = (
            f"岗位匹配关注项：{focus}\n"
            "建议输出匹配矩阵：岗位要求 / 已有项目证据 / 风险缺口 / 补强动作。"
        )
        return AgentToolResult("job_match", "岗位匹配分析工具", content)

    def _tool_resume_diagnosis(self, query: str, memory_items: list[dict]) -> AgentToolResult:
        content = (
            "简历诊断规则：检查项目是否包含问题定义、技术方案、指标结果、个人贡献和复盘改进。\n"
            "弱表达处理：将“负责、参与、熟悉”等动词改成可验证动作和量化结果。\n"
            "算法岗表达：突出数据流、模型/检索策略、评估指标、误差分析和上线约束。"
        )
        return AgentToolResult("resume_diagnosis", "简历表达诊断工具", content)

    def _tool_interview_coach(self, query: str, memory_items: list[dict]) -> AgentToolResult:
        content = (
            "面试追问策略：先问项目动机，再追问技术选择、失败案例、评估指标、线上风险和可扩展性。\n"
            "回答结构建议：背景 - 决策 - 实验/证据 - 结果 - 反思。"
        )
        return AgentToolResult("interview_coach", "模拟面试教练工具", content)

    def _tool_gap_analysis(self, query: str, memory_items: list[dict]) -> AgentToolResult:
        content = (
            "能力差距分析维度：岗位硬技能、项目证据、量化指标、工程落地、面试可解释性。\n"
            "补强路线：优先补真实 JD 对齐、RAG 评估结果、检索消融对比和项目答辩口径。"
        )
        return AgentToolResult("gap_analysis", "能力差距分析工具", content)

    def _reflect(self, query: str, plan: AgentPlan, tool_results: list[AgentToolResult]) -> str:
        failed_tools = [item.title for item in tool_results if item.metadata.get("error")]
        has_evidence = any(item.name == "hybrid_retrieval" and item.metadata.get("doc_count", 0) > 0 for item in tool_results)
        fallback = self._fallback_reflection(failed_tools, has_evidence)
        if self.reflect_llm is None:
            return fallback
        try:
            from langchain_core.messages import HumanMessage

            prompt = f"""
请作为 CareerLens 的 Reflection 模块，基于工具结果给出一句中文反思结论。
重点检查：是否有知识库证据、是否存在工具失败、是否可能编造简历经历或指标。

用户问题：{query}
任务模式：{plan.mode}
工具结果摘要：
{json.dumps([{"tool": r.name, "metadata": r.metadata, "content": r.content[:240]} for r in tool_results], ensure_ascii=False)}
"""
            resp = self.reflect_llm.invoke([HumanMessage(content=prompt)])
            content = getattr(resp, "content", "").strip()
            return content[:260] or fallback
        except Exception as exc:
            logger.error(f"[Agent] LLM Reflection 失败，使用兜底反思: {exc}")
            return fallback

    def _fallback_reflection(self, failed_tools: list[str], has_evidence: bool) -> str:
        if failed_tools:
            return f"部分工具失败：{'、'.join(failed_tools)}；最终回答需要明确不确定性并给出补充材料建议。"
        if has_evidence:
            return "已召回知识库证据，可以输出具体结论；仍需避免编造用户未提供的经历、公司要求和量化指标。"
        return "知识库证据不足，应先给通用框架，并提醒用户补充真实 JD、简历、项目说明或面试题库。"

    def _keyword_hits(self, text: str, keywords: list[str]) -> list[str]:
        lower = text.lower()
        return [kw for kw in keywords if kw.lower() in lower or kw in text]
