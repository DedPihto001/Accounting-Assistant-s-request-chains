"""
Помощник бухгалтера — цепочка запросов (Chains) из 4 звеньев.

Построена по методике урока VPf05 «Цепочки запросов» (Zerocoder University):
каждое звено — связка `prompt | llm | StrOutputParser()`, вывод одного звена
становится входом следующего, конкретизация результата происходит в процессе
цепочки, а не после финального ответа.

Звенья:
    1. analysis_chain — анализ задачи бухгалтера -> JSON-спецификация
    2. tools_chain    — подбор инструментов по спецификации -> JSON
    3. answer_chain   — реализация: генерация результата (черновик документа)
    4. review_chain   — проверка/ревью черновика + статическая проверка без LLM
"""

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

# --- Справочник типовых задач (по памятке «26 задач бухгалтера, которые можно отдать ИИ»)
TASKS_REFERENCE = """
Типовые задачи бухгалтера (выбери ближайшую по смыслу):
 1. Разобрать требование ФНС и найти правовую практику
 2. Сверить КУДиР с фактическими поступлениями
 3. Подготовить черновик пояснений в ФНС после сверки
 4. Классифицировать большой массив поступлений
 5. Проверить контрагента по открытым источникам
 6. Подготовить черновик письма / ответа клиенту или в инспекцию
 7. Посчитать налог / взносы / пени по заданным данным
 8. Составить регламент или инструкцию по участку учёта
"""

# ---------------------------------------------------------------------------
# Вспомогательные функции (шаги без модели — как в уроке: RunnableLambda)
# ---------------------------------------------------------------------------

def parse_json_spec(text: str) -> dict:
    """Разбор JSON-спецификации из ответа модели (срезает code fences)."""
    cleaned = strip_code_fences(text)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"Модель не вернула JSON: {text[:200]}")
    return json.loads(match.group(0))


def strip_code_fences(text: str) -> str:
    """Срезание обрамления ```json ... ``` вокруг ответа модели."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return text.strip()


def minimal_static_review(answer: str) -> list[str]:
    """Статическая проверка результата БЕЗ модели (аналог ast-проверки из урока).

    Проверяет обязательные признаки безопасного ответа бухгалтерского помощника:
    финальная проверка всегда остаётся за бухгалтером, ИИ — не источник истины.
    """
    issues = []
    lowered = answer.lower()
    if "проверить" not in lowered and "проверьте" not in lowered:
        issues.append("Нет раздела «Что проверить бухгалтеру» — нарушение регламента памятки")
    if "не является источником истины" not in lowered and "требует проверки" not in lowered:
        issues.append("Нет оговорки, что вывод ИИ требует проверки человеком")
    for bad in ("гарантирую", "точно не будет штрафа", "инспекция примет"):
        if bad in lowered:
            issues.append(f"Недопустимая категоричная формулировка: «{bad}»")
    return issues


# ---------------------------------------------------------------------------
# Построение цепочки
# ---------------------------------------------------------------------------

def build_chain(llm):
    """Собирает цепочку из 4 звеньев вокруг переданной LLM."""

    # --- Звено 1. Анализ задачи -> JSON-спецификация -------------------------
    analysis_prompt = PromptTemplate(
        input_variables=["task", "data", "tasks_reference"],
        template=(
            "Ты — диспетчер ИИ-помощника бухгалтера. Проанализируй задачу и верни "
            "СТРОГО JSON со полями: task_type (номер и название из справочника), "
            "goal (что должен получить бухгалтер), input_data (какие данные даны), "
            "output_format (форма результата), risk_level (low/medium/high — насколько "
            "ответ влияет на налоговый вывод), needs_sources (нужны ли ссылки на НК РФ, "
            "письма ФНС/Минфина, судебную практику).\n"
            "Ничего, кроме JSON, не выводи.\n\n"
            "Справочник задач:\n{tasks_reference}\n\n"
            "Задача бухгалтера: {task}\n"
            "Исходные данные: {data}"
        ),
    )
    analysis_chain = (
        analysis_prompt | llm | StrOutputParser() | RunnableLambda(parse_json_spec)
    )

    # --- Звено 2. Подбор инструментов по спецификации ------------------------
    tools_prompt = PromptTemplate(
        input_variables=["spec"],
        template=(
            "Ты подбираешь инструменты для ИИ-помощника бухгалтера. По спецификации "
            "задачи верни СТРОГО JSON со полями: search_tool (чем искать нормативку и "
            "практику — нужен поиск со ссылками на первоисточники), data_tool (чем "
            "обрабатывать таблицы/документы), compute_tool (нужен ли калькулятор/код "
            "для расчётов), checks (список из 3-5 пунктов: что звено реализации обязано "
            "НЕ делать — например, не выдумывать нормы, не править исходные данные).\n"
            "Ничего, кроме JSON, не выводи.\n\n"
            "Спецификация задачи: {spec}"
        ),
    )
    tools_chain = (
        tools_prompt | llm | StrOutputParser() | RunnableLambda(parse_json_spec)
    )

    # --- Звено 3. Реализация: генерация результата ---------------------------
    answer_prompt = PromptTemplate(
        input_variables=["spec", "tools", "data"],
        template=(
            "Ты — ИИ-помощник бухгалтера. Выполни задачу по спецификации, используя "
            "только выбранные инструменты и переданные данные.\n"
            "Жёсткие правила: не выдумывай нормы законодательства и реквизиты "
            "документов; если данных недостаточно — прямо так и укажи; ничего не "
            "исправляй в исходных данных; соблюдай чек-лист запретов из блока "
            "инструментов.\n"
            "Структура ответа: результат в формате {spec} -> затем раздел "
            "«Что проверить бухгалтеру» -> затем фраза-оговорка, что вывод ИИ "
            "не является источником истины и требует проверки.\n\n"
            "Спецификация: {spec}\n"
            "Инструменты и чек-лист: {tools}\n"
            "Исходные данные: {data}"
        ),
    )
    answer_chain = answer_prompt | llm | StrOutputParser() | RunnableLambda(strip_code_fences)

    # --- Звено 4. Проверка / ревью -------------------------------------------
    review_prompt = PromptTemplate(
        input_variables=["spec", "answer", "static_issues"],
        template=(
            "Ты — ревьюер ответов ИИ-помощника бухгалтера. Проверь черновик по "
            "спецификации задачи и верни: 1) вердикт OK/FIX; 2) список найденных "
            "проблем (выдуманные нормы, непроверяемые суммы, нарушения чек-листа, "
            "отсутствие оговорок); 3) исправленную версию, если вердикт FIX.\n"
            "Учитывай также результаты статической проверки без модели.\n\n"
            "Спецификация: {spec}\n"
            "Проблемы статической проверки: {static_issues}\n"
            "Черновик ответа:\n{answer}"
        ),
    )
    review_chain = review_prompt | llm | StrOutputParser()

    return analysis_chain, tools_chain, answer_chain, review_chain


def run_chain(llm, task: str, data: str, verbose: bool = True) -> dict:
    """Прогоняет всю цепочку: вывод каждого звена -> вход следующего."""
    analysis_chain, tools_chain, answer_chain, review_chain = build_chain(llm)

    print("=" * 72)
    print("ЗВЕНО 1/4 · АНАЛИЗ ЗАДАЧИ")
    print("=" * 72)
    spec = analysis_chain.invoke(
        {"task": task, "data": data, "tasks_reference": TASKS_REFERENCE}
    )
    print(json.dumps(spec, ensure_ascii=False, indent=2))

    print("\n" + "=" * 72)
    print("ЗВЕНО 2/4 · ПОДБОР ИНСТРУМЕНТОВ")
    print("=" * 72)
    tools = tools_chain.invoke({"spec": json.dumps(spec, ensure_ascii=False)})
    print(json.dumps(tools, ensure_ascii=False, indent=2))

    print("\n" + "=" * 72)
    print("ЗВЕНО 3/4 · РЕАЛИЗАЦИЯ (ГЕНЕРАЦИЯ РЕЗУЛЬТАТА)")
    print("=" * 72)
    answer = answer_chain.invoke(
        {
            "spec": json.dumps(spec, ensure_ascii=False),
            "tools": json.dumps(tools, ensure_ascii=False),
            "data": data,
        }
    )
    print(answer)

    print("\n" + "=" * 72)
    print("ЗВЕНО 4/4 · ПРОВЕРКА / РЕВЬЮ")
    print("=" * 72)
    static_issues = minimal_static_review(answer)
    print(f"Статическая проверка без LLM: "
          f"{'OK' if not static_issues else static_issues}")
    review = review_chain.invoke(
        {
            "spec": json.dumps(spec, ensure_ascii=False),
            "answer": answer,
            "static_issues": static_issues or "нет",
        }
    )
    print(review)

    return {"spec": spec, "tools": tools, "answer": answer,
            "static_issues": static_issues, "review": review}
