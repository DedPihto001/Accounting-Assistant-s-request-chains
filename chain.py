"""
Боевой запуск цепочки «Помощник бухгалтера» с реальной LLM.

Требуется: pip install langchain-core langchain-openai
API-ключ берётся ТОЛЬКО из переменной окружения (как в уроке VPf05):
    set OPENAI_API_KEY=sk-...        (Windows)
    export OPENAI_API_KEY=sk-...     (Linux/macOS)

Запуск:  python chain.py
"""

import os
import sys

from accountant_chain import run_chain

TASK = (
    "Пришло требование ФНС по НДС за 3 квартал 2026: инспекция видит расхождение "
    "между декларацией и данными АСК НДС-2 на 184 500 руб. Нужно подготовить "
    "черновик пояснений в инспекцию."
)

DATA = """
Выписка из сверки (обезличенная):
 - счёт-фактура № 112 от 15.08.2026, сумма 184 500 руб., поставщик ООО «Вектор»;
 - в книге продаж запись есть, у покупателя вычет заявлен;
 - в АСК НДС-2 счёт-фактура отсутствует (разрыв по цепочке контрагентов).
Дополнительно: поставщик на запросы не отвечает, договор и акты на руках.
"""


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit(
            "Не задана переменная окружения OPENAI_API_KEY.\n"
            "Для демонстрации без ключа запустите: python demo.py"
        )

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
    run_chain(llm, task=TASK, data=DATA)


if __name__ == "__main__":
    main()
