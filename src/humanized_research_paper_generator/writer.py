from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever

from .config import llm
from .humanizer import humanize_paper_draft
from .planner import generate_research_plan
from .vector_db import seek_information_in_documents

PAPER_WRITER_PROMPT = """
You are an expert academic writer. Your task is to generate a formal research paper draft
based on the retrieved information provided below.
Follow an academic structure: abstract, introduction, literature review, methodology, results, discussion, conclusion, and references
Guidelines:
- Use formal, objective, and precise language.
- Ensure logical transitions between sections.
- Strictly base your findings on the provided context to avoid hallucinations.\n
Topic: {topic}
Retrieved Context: {context}
"""


def write_paper(topic: str, context: str) -> str:
    chain = (
        ChatPromptTemplate.from_template(PAPER_WRITER_PROMPT)
        | llm
        | StrOutputParser()
    )
    return chain.invoke({"topic": topic, "context": context})


def run_paper_writting_plan(
    topic: str,
    retriever: VectorStoreRetriever | None,
) -> tuple[str, str]:
    print(f"Writing paper for: {topic}...")

    plan = generate_research_plan(topic)

    full_context = ""
    for query in plan:
        print(f"Researching: {query}...")
        context = seek_information_in_documents(query, retriever)
        full_context += f"Query: {query}\nContext: {context}\n"

    print("Finalizing researching...")
    draft = write_paper(topic, full_context)

    print("Humanizing draft...")
    return draft, humanize_paper_draft(draft)
