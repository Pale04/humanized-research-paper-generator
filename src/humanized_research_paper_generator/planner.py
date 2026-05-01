import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import llm

PLANNER_PROMPT = """
You are a research strategist. Given a topic, create a logical outline for a formal research paper.
Return ONLY a JSON list of 5 specific queries to retrive necesary information from a Vectorial DB.
Example: ["sentence 1", "sentence 2"]
Topic: {topic}
"""


def generate_research_plan(topic: str) -> list[str]:
    chain = ChatPromptTemplate.from_template(PLANNER_PROMPT) | llm | StrOutputParser()
    response = chain.invoke({"topic": topic})
    try:
        plan = json.loads(response)
        if isinstance(plan, list):
            return [str(item) for item in plan]
        return []
    except json.JSONDecodeError:
        print(f"Error parsing planner response: {response}")
        return []
