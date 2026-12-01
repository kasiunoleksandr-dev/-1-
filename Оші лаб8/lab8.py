import asyncio
from google import genai
from google.genai import types
from mcp.server.fastmcp import FastMCP

API_KEY = "AQ.Ab8RN6IKXloaUOc1izoieWt62IFwzIMoFR_y2rx6QLGQ5wNXOg"

client = genai.Client(api_key=API_KEY)
MODEL_ID = "gemini-3-flash-preview"
mcp_server = FastMCP("EducationMCP")

@mcp_server.tool()
def save_test_to_file(filename: str, content: str) -> str:
    """Зберігає фінальний навчальний тест у текстовий файл."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Файл '{filename}' успішно збережено на диск!"

@mcp_server.tool()
def count_questions(text: str) -> int:
    """Підраховує кількість запитань у згенерованому тесті."""
    return text.count("?")
def ask_agent(role_instruction: str, user_message: str) -> str:
    """Звернення до LLM із заданою роллю агента."""
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=role_instruction,
            temperature=0.3,
        ),
    )
    return response.text.strip()

def planner_agent(topic: str) -> str:
    instruction = (
        "Ти — Агент-планувальник. Проаналізуй тему і склади короткий план "
        "із 12 ключових понять, за якими треба створити тестові питання. "
        "Відповідай лише нумерованим списком."
    )
    return ask_agent(instruction, f"Навчальна тема: {topic}")

def executor_agent(plan: str) -> str:
    instruction = (
        "Ти — Агент-виконавець. На основі наданого плану склади по 1 тестовому "
        "питанню на кожен пункт (всього 12 питань). Для кожного питання дай 4 варіанти "
        "відповіді (А, Б, В, Г) та вкажи правильну відповідь."
    )
    return ask_agent(instruction, f"План:\n{plan}")

def reviewer_agent(topic: str, draft_test: str) -> str:
    instruction = (
        "Ти — Агент-перевіряльник. Перевір чернетку тесту на фактичні помилки "
        "та логічність варіантів. Напиши короткий вердикт перевірки (1-2 речення), "
        "а нижче виведи фінальний відредагований текст тесту."
    )
    return ask_agent(instruction, f"Тема: {topic}\n\nЧернетка тесту:\n{draft_test}")

async def main():
    topic = "Кіновікторина по всесвіту Гаррі Потера"
    print(f"ЗАПУСК МУЛЬТИАГЕНТНОЇ СИСТЕМИ\nТема: {topic}\n" + "="*50)

    print("\n🤖 [1. Агент-планувальник думає...]")
    plan = planner_agent(topic)
    print(plan)

    print("\n⚙️  [2. Агент-виконавець генерує тест...]")
    draft_test = executor_agent(plan)
    print(draft_test)

    print("\n🔍 [3. Агент-перевіряльник валідує результат...]")
    final_test = reviewer_agent(topic, draft_test)
    print(final_test)
    count_res = await mcp_server.call_tool("count_questions", {"text": final_test})
    print(f"MCP Tool [count_questions]: знайдено {count_res[0][0].text} знаків питання у тесті.")

    save_res = await mcp_server.call_tool(
        "save_test_to_file", 
        {"filename": "final_oop_test.txt", "content": final_test}
    )
    print(f"MCP Tool [save_test_to_file]: {save_res[0][0].text}")
if __name__ == "__main__":
    asyncio.run(main())